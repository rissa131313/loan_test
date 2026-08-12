from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import settings


PRODUCT_ALIASES = {
    "INTEGRATED": {"통합", "추천", "비교", "전세대출"},
    "HUG": {"hug", "주택도시보증", "주택도시보증공사", "반환보증"},
    "HF": {"hf", "주택금융공사", "주금공"},
    "SGI": {"sgi", "서울보증", "서울보증보험"},
    "MORTGAGE": {"mortgage", "주택담보대출", "주담대", "담보대출"},
}


@dataclass(frozen=True)
class KnowledgeBase:
    system_prompt: str
    fewshot: dict[str, Any]
    qa: dict[str, Any]
    qa_dataset: dict[str, Any]
    spec_overlay: dict[str, Any]
    products: dict[str, dict[str, Any]]
    product_files: dict[str, str]
    # MORTGAGE 전용 Q&A. JEONSE의 qa/qa_dataset과는 물리적으로 분리된 별도 필드이며,
    # qa_index.py에서도 별도 문서 컬렉션으로만 색인되어 JEONSE 검색 결과와 섞이지 않는다.
    mortgage_qa: dict[str, Any]
    # MORTGAGE 전용 spec overlay. JEONSE의 spec_overlay와는 물리적으로 분리된 별도 필드다.
    mortgage_spec_overlay: dict[str, Any]

    def available_product_codes(self) -> list[str]:
        return sorted(self.products)

    def product_exists(self, product_code: str) -> bool:
        return product_code.upper() in self.products

    def get_product(self, product_code: str) -> dict[str, Any]:
        code = product_code.upper()
        if code not in self.products:
            raise KeyError(f"Product flow is not loaded: {code}")
        return self.products[code]


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _load_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return _load_json(path)


def _product_code_from_filename(path: Path) -> str | None:
    stem = path.stem.upper()
    if stem.endswith("_COMBINED"):
        return stem.removesuffix("_COMBINED")
    return None


def load_knowledge_base() -> KnowledgeBase:
    product_files: dict[str, str] = {}
    products: dict[str, dict[str, Any]] = {}

    # product_json이 Domain별 폴더(DataSet/Jeonsae/Product_json, DataSet/Mortgage/Product_json)로
    # 나뉘어 있으므로 product_dir(DataSet) 하위를 재귀적으로 훑는다.
    for path in sorted(settings.product_dir.rglob("*_combined.json")):
        if "__MACOSX" in path.parts:
            continue
        code = _product_code_from_filename(path)
        if not code:
            continue
        products[code] = _load_json(path)
        product_files[code] = path.name

    return KnowledgeBase(
        system_prompt=_read_text(settings.system_prompt_path),
        fewshot=_load_json(settings.fewshot_path),
        qa=_load_json(settings.qa_path),
        qa_dataset=_load_json(settings.qa_dataset_path),
        spec_overlay=_load_json(settings.spec_overlay_path),
        products=products,
        product_files=product_files,
        mortgage_qa=_load_json_if_exists(settings.mortgage_qa_path),
        mortgage_spec_overlay=_load_json_if_exists(settings.mortgage_spec_overlay_path),
    )


def infer_product_code(message: str, fallback: str = "INTEGRATED") -> str:
    normalized = message.lower()
    for code in ("MORTGAGE", "HUG", "SGI", "HF"):
        if any(alias.lower() in normalized for alias in PRODUCT_ALIASES[code]):
            return code
    return fallback


# 상위 상담 Domain 정의. MORTGAGE(주택담보대출)와 JEONSE(신한 쏠편한 전세대출: INTEGRATED/HUG/HF/SGI)는
# Knowledge/Flow/Slot/Q&A/Fallback을 서로 공유하지 않는 별개 상담 영역이다.
LOAN_DOMAINS: dict[str, set[str]] = {
    "MORTGAGE": {"MORTGAGE"},
    "JEONSE": {"INTEGRATED", "HUG", "HF", "SGI"},
}


def domain_for_product_code(product_code: str | None) -> str | None:
    """product_code가 속한 loan_domain을 반환한다. 알 수 없는 코드면 None."""
    code = (product_code or "").upper()
    for domain, codes in LOAN_DOMAINS.items():
        if code in codes:
            return domain
    return None


def infer_loan_domain(message: str) -> str | None:
    """최초 진입 메시지에서 상담 Domain을 판별한다.

    메시지가 한쪽 Domain의 상품/별칭 키워드만 명확히 포함하면 해당 Domain을,
    양쪽 모두 없거나 양쪽 다 섞여 있어 모호하면 None을 반환한다(호출측이 최초 진입
    선택 화면을 노출해야 함을 의미).
    """
    mortgage_hit = message_mentions_domain(message, "MORTGAGE")
    jeonse_hit = message_mentions_domain(message, "JEONSE")
    if mortgage_hit and not jeonse_hit:
        return "MORTGAGE"
    if jeonse_hit and not mortgage_hit:
        return "JEONSE"
    return None


def message_mentions_domain(message: str, domain: str) -> bool:
    """메시지가 특정 domain에 속한 상품 별칭 키워드를 포함하는지 확인한다.

    다른 domain 키워드가 함께 있는지 여부와 무관하게, 지정된 domain 쪽 키워드
    존재 여부만 독립적으로 판단한다. (예: "주담대 한도랑 HUG 한도 비교해줘"는
    MORTGAGE/JEONSE 키워드를 모두 포함하지만, 각각에 대해 True를 반환해야 한다.)
    """
    normalized = message.lower()
    codes = LOAN_DOMAINS.get(domain, set())
    return any(alias.lower() in normalized for code in codes for alias in PRODUCT_ALIASES.get(code, set()))


def infer_entry_section(message: str) -> str:
    text = message.lower()
    keyword_map = [
        ("LIMIT", ("한도", "얼마", "최대")),
        ("RATE", ("금리", "이자", "상환")),
        ("APPLY", ("신청", "접수", "서류", "실행")),
        ("HOUSING", ("주택", "아파트", "빌라", "시세", "보증금", "주소")),
        ("CUSTOMER", ("자격", "가능", "무주택", "1주택", "재직", "계약")),
    ]
    for section, keywords in keyword_map:
        if any(keyword in text for keyword in keywords):
            return section
    return "PRODUCT"

