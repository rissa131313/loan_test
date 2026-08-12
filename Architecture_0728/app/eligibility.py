from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


PRODUCT_ORDER = ("SGI", "HUG", "HF")


@dataclass(frozen=True)
class SourceRef:
    source: str
    path: str
    rule: str


@dataclass
class EligibilityResult:
    product_code: str
    status: str
    reasons: list[str] = field(default_factory=list)
    missing_slots: list[str] = field(default_factory=list)
    source_refs: list[SourceRef] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["sourceRefs"] = data.pop("source_refs")
        data["missingSlots"] = data.pop("missing_slots")
        data["productCode"] = data.pop("product_code")
        return data


COMMON_HOME_REF = SourceRef(
    source="combined-json",
    path="HUG/SGI/HF CUSTOMER 주택보유수 step",
    rule="2주택자는 전세대출 신청 불가, 1주택자는 규제지역 여부 확인",
)

REGULATED_AREA_REF = SourceRef(
    source="combined-json",
    path="HUG/SGI/HF CUSTOMER 규제지역 확인 step",
    rule="대출신청일 현재도 투기/투기과열지구 소재 3억원 초과 주택이면 신청 불가",
)

CONTRACT_REF = SourceRef(
    source="fewshot-json",
    path="fewshots[id=FS04]",
    rule="1년 이상 임대차계약 및 임차보증금 5% 이상 지급 여부는 공통 조건으로 확인",
)

HUG_CO_TENANT_REF = SourceRef(
    source="HUG_combined.json",
    path="CUSTOMER03_01/CUSTOMER03_02 -> CUSTOMER04_02",
    rule="공동임차인은 HUG 전세대출 취급 불가",
)

HF_CO_TENANT_REF = SourceRef(
    source="HF_combined.json",
    path="CUSTOMER04 -> CUSTOMER05_02",
    rule="공동임차인은 HF 전세대출 취급 불가",
)

SGI_CHANNEL_REF = SourceRef(
    source="SGI_combined.json",
    path="CUSTOMER01_01",
    rule="공동임차인 등 비대면 제한 사유가 있으면 비대면 신청 계속 진행이 어려움",
)

SGI_FINANCIAL_BURDEN_REF = SourceRef(
    source="SGI_combined.json",
    path="CUSTOMER04_01 -> CUSTOMER05_02",
    rule="금융비용부담률이 40%를 초과할 경우 SGI 상품 이용 어려움",
)

SGI_HOUSING_REF = SourceRef(
    source="SGI_combined.json",
    path="HOUSING01 -> HOUSING02_03",
    rule="기타 주택은 SGI 대상 주택 아님",
)

HF_EMPLOYMENT_REF = SourceRef(
    source="HF_combined.json",
    path="CUSTOMER02_01 -> CUSTOMER03_02",
    rule="HF는 1년 이상 재직 직장인 또는 소득금액증명원 스크래핑 가능한 개인사업자 조건 필요",
)

HUG_OWNER_REF = SourceRef(
    source="HUG_combined.json",
    path="CUSTOMER04_01 -> CUSTOMER05_01/CUSTOMER05_02/CUSTOMER05_03/CUSTOMER05_04",
    rule="HUG는 임대인 소유 3개월 이상, 최초 수분양자, 임차인 현직장 1년 이상 중 하나 필요",
)


def evaluate_products(slots: dict[str, Any]) -> list[dict[str, Any]]:
    return [evaluate_product(code, slots).to_dict() for code in PRODUCT_ORDER]


# 신청 가능성이 높을수록 낮은 값. possible > needs_more_info > ineligible 순으로
# 우선하고, 같은 상태에서는 미확인 조건(missing slots)이 적을수록 신청에 더 가깝다.
STATUS_RANK = {"possible": 0, "needs_more_info": 1, "ineligible": 2}


def _rank_sort_key(item: dict[str, Any]) -> tuple[int, int, int]:
    status_priority = STATUS_RANK.get(item.get("status"), 99)
    missing = len(item.get("missingSlots") or [])
    # PRODUCT_ORDER(한도 큰 순)를 최종 동점 처리 기준으로 사용
    order = PRODUCT_ORDER.index(item["productCode"]) if item.get("productCode") in PRODUCT_ORDER else 99
    return (status_priority, missing, order)


def rank_products(slots: dict[str, Any]) -> list[dict[str, Any]]:
    """상품 평가 결과를 신청 가능성이 높은 순으로 정렬해 반환한다."""
    return sorted(evaluate_products(slots), key=_rank_sort_key)


def evaluate_product(product_code: str, slots: dict[str, Any]) -> EligibilityResult:
    result = EligibilityResult(product_code=product_code, status="needs_more_info")
    _apply_common_rules(result, slots)
    if result.status == "ineligible":
        return result

    if product_code == "SGI":
        _apply_sgi_rules(result, slots)
    elif product_code == "HUG":
        _apply_hug_rules(result, slots)
    elif product_code == "HF":
        _apply_hf_rules(result, slots)
    else:
        result.reasons.append("알 수 없는 상품 코드입니다.")

    if result.status != "ineligible":
        _finalize_status(result)
    return result


def _apply_common_rules(result: EligibilityResult, slots: dict[str, Any]) -> None:
    home_ownership = slots.get("home_ownership")
    if home_ownership == "2주택":
        _mark_ineligible(
            result,
            "부부합산 주택보유수가 2주택 이상이면 대출 신청이 불가능합니다.",
            COMMON_HOME_REF,
        )
        return
    if home_ownership == "1주택" and slots.get("regulated_area_current") is True:
        _mark_ineligible(
            result,
            "1주택자가 대출신청일 현재도 규제지역 조건에 해당하면 신청이 불가능합니다.",
            REGULATED_AREA_REF,
        )
        return
    if home_ownership == "1주택" and "regulated_area_current" not in slots:
        _need(result, "regulated_area_current", "1주택자는 대출신청일 기준 규제지역 여부 확인이 필요합니다.", REGULATED_AREA_REF)
    if home_ownership not in {"무주택", "1주택", "2주택"}:
        _need(result, "home_ownership", "부부합산 주택보유수 확인이 필요합니다.", COMMON_HOME_REF)

    if slots.get("contract_status") in {None, "", "mentioned"}:
        _need(result, "contract_status", "임대차계약 체결 여부 확인이 필요합니다.", CONTRACT_REF)
    if "paid_deposit_5_percent" not in slots:
        _need(result, "paid_deposit_5_percent", "임차보증금 5% 이상 지급 여부 확인이 필요합니다.", CONTRACT_REF)


def _apply_sgi_rules(result: EligibilityResult, slots: dict[str, Any]) -> None:
    if slots.get("financial_burden_over_40") is True:
        _mark_ineligible(result, "금융비용부담률이 40%를 초과하면 SGI 상품 이용이 어렵습니다.", SGI_FINANCIAL_BURDEN_REF)
        return
    if "financial_burden_over_40" not in slots:
        _need(result, "financial_burden_over_40", "SGI는 금융비용부담률 40% 이내 여부 확인이 필요합니다.", SGI_FINANCIAL_BURDEN_REF)

    if slots.get("housing_type") == "기타 주택":
        _mark_ineligible(result, "기타 주택은 SGI 대상 주택이 아닙니다.", SGI_HOUSING_REF)
        return
    if slots.get("housing_type") not in {"아파트", "연립, 다세대"}:
        _need(result, "housing_type", "SGI는 주택 유형 확인 및 시세/공시가격 조회가 필요합니다.", SGI_HOUSING_REF)

    if slots.get("co_tenant") is True:
        _need(result, "sgi_channel_review", "공동임차인은 SGI 비대면 진행 제한 사유에 해당할 수 있어 추가 확인이 필요합니다.", SGI_CHANNEL_REF)


def _apply_hug_rules(result: EligibilityResult, slots: dict[str, Any]) -> None:
    if slots.get("co_tenant") is True:
        _mark_ineligible(result, "공동임차인은 HUG 전세대출 취급이 불가능합니다.", HUG_CO_TENANT_REF)
        return
    if "co_tenant" not in slots:
        _need(result, "co_tenant", "HUG는 공동임차인 여부 확인이 필요합니다.", HUG_CO_TENANT_REF)

    if slots.get("hug_owner_condition") == "none":
        _mark_ineligible(result, "HUG 임대인/임차인 예외 조건 중 어느 하나도 해당하지 않으면 대출승인이 불가능합니다.", HUG_OWNER_REF)
        return
    if "hug_owner_condition" not in slots:
        _need(result, "hug_owner_condition", "HUG는 임대인 소유기간, 최초 수분양자, 임차인 재직 예외 중 해당 조건 확인이 필요합니다.", HUG_OWNER_REF)


def _apply_hf_rules(result: EligibilityResult, slots: dict[str, Any]) -> None:
    if slots.get("co_tenant") is True:
        _mark_ineligible(result, "공동임차인은 HF 전세대출 취급이 불가능합니다.", HF_CO_TENANT_REF)
        return
    if "co_tenant" not in slots:
        _need(result, "co_tenant", "HF는 공동임차인 여부 확인이 필요합니다.", HF_CO_TENANT_REF)

    employment_type = slots.get("employment_type")
    if employment_type == "none":
        _mark_ineligible(result, "HF는 1년 이상 재직 직장인 또는 소득금액증명원 스크래핑 가능한 개인사업자 조건이 필요합니다.", HF_EMPLOYMENT_REF)
        return
    if employment_type == "business_owner":
        if slots.get("income_certificate_scraping_available") is False:
            _mark_ineligible(result, "HF는 개인사업자의 경우 소득금액증명원 스크래핑이 가능해야 신청 조건을 충족합니다.", HF_EMPLOYMENT_REF)
            return
        if slots.get("income_certificate_scraping_available") is not True:
            _need(result, "income_certificate_scraping_available", "HF는 개인사업자의 경우 소득금액증명원 스크래핑 가능 여부 확인이 필요합니다.", HF_EMPLOYMENT_REF)
            return
    if employment_type not in {"employee", "business_owner"}:
        _need(result, "employment_type", "HF는 재직 또는 소득 증빙 조건 확인이 필요합니다.", HF_EMPLOYMENT_REF)


def _need(result: EligibilityResult, slot_name: str, reason: str, ref: SourceRef) -> None:
    if slot_name not in result.missing_slots:
        result.missing_slots.append(slot_name)
    if reason not in result.reasons:
        result.reasons.append(reason)
    if ref not in result.source_refs:
        result.source_refs.append(ref)


def _mark_ineligible(result: EligibilityResult, reason: str, ref: SourceRef) -> None:
    result.status = "ineligible"
    result.reasons = [reason]
    result.missing_slots = []
    result.source_refs = [ref]


def _finalize_status(result: EligibilityResult) -> None:
    if result.missing_slots:
        result.status = "needs_more_info"
    else:
        result.status = "possible"
        result.reasons.append("현재 수집된 조건 기준으로 명확한 부적합 사유는 확인되지 않았습니다.")
