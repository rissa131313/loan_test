from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable


BASE_URL = "http://127.0.0.1:8011"
PROVIDER = "qwen"
REPEAT_COUNT = 3
REPORT_DIR = Path(__file__).resolve().parent.parent / "reports"


@dataclass
class Turn:
    message: str
    response: dict[str, Any]


@dataclass
class Scenario:
    name: str
    objective: str
    messages: list[str]
    checks: list[tuple[str, Callable[[list[Turn]], bool]]]


def post(path: str, payload: dict[str, Any], timeout: int = 180) -> dict[str, Any]:
    request = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc


def start_session(message: str) -> tuple[str, dict[str, Any]]:
    data = post("/sessions", {"message": message, "modelProvider": PROVIDER})
    return data["session"]["session_id"], data["response"]


def send_message(session_id: str, message: str) -> dict[str, Any]:
    return post(f"/sessions/{session_id}/messages", {"message": message})["response"]


def run_scenario(scenario: Scenario, iteration: int) -> dict[str, Any]:
    started = time.perf_counter()
    session_id, first_response = start_session(scenario.messages[0])
    turns = [Turn(scenario.messages[0], first_response)]
    for message in scenario.messages[1:]:
        turns.append(Turn(message, send_message(session_id, message)))

    checks = []
    for name, predicate in scenario.checks:
        ok = False
        error = None
        try:
            ok = bool(predicate(turns))
        except Exception as exc:  # noqa: BLE001 - test evidence.
            error = str(exc)
        checks.append({"name": name, "ok": ok, "error": error})

    return {
        "scenario": scenario.name,
        "objective": scenario.objective,
        "iteration": iteration,
        "sessionId": session_id,
        "ok": all(item["ok"] for item in checks),
        "elapsedSec": round(time.perf_counter() - started, 2),
        "checks": checks,
        "turns": [
            {
                "user": turn.message,
                "response": summarize_response(turn.response),
            }
            for turn in turns
        ],
    }


def summarize_response(response: dict[str, Any]) -> dict[str, Any]:
    metadata = response.get("metadata") or {}
    qa = metadata.get("qa") or {}
    trace = metadata.get("trace") or []
    return {
        "productCode": response.get("productCode"),
        "stepId": response.get("stepId"),
        "answerSource": metadata.get("answerSource"),
        "qaMatched": qa.get("matchedQuestion"),
        "traceStages": [event.get("stage") for event in trace],
        "slots": metadata.get("slots"),
        "options": [item.get("label") for item in response.get("options") or []],
        "message": response.get("message"),
    }


def text(turns: list[Turn], index: int = -1) -> str:
    return str(turns[index].response.get("message") or "")


def step(turns: list[Turn], index: int = -1) -> str:
    return str(turns[index].response.get("stepId") or "")


def product(turns: list[Turn], index: int = -1) -> str:
    return str(turns[index].response.get("productCode") or "")


def options(turns: list[Turn], index: int = -1) -> set[str]:
    return {str(item.get("label") or "") for item in turns[index].response.get("options") or []}


def qa_product(turns: list[Turn], index: int = -1) -> str:
    matched = (turns[index].response.get("metadata") or {}).get("qa", {}).get("matchedQuestion") or {}
    return str(matched.get("product") or "")


def qa_intent(turns: list[Turn], index: int = -1) -> str:
    matched = (turns[index].response.get("metadata") or {}).get("qa", {}).get("matchedQuestion") or {}
    return str(matched.get("intent") or "")


def trace(turns: list[Turn], index: int = -1) -> list[str]:
    return [str(event.get("stage") or "") for event in turns[index].response.get("metadata", {}).get("trace", [])]


def slots(turns: list[Turn], index: int = -1) -> dict[str, Any]:
    return dict(turns[index].response.get("metadata", {}).get("slots") or {})


def has_any(value: str, needles: list[str]) -> bool:
    return any(needle in value for needle in needles)


def has_all(value: str, needles: list[str]) -> bool:
    return all(needle in value for needle in needles)


def scenarios() -> list[Scenario]:
    return [
        Scenario(
            name="P4_01_compound_three_way_interlude",
            objective="한 턴의 3개 Q&A를 분해해 각각 검색하고 현재 step으로 복귀한다.",
            messages=[
                "전세대출 상담해줘",
                "나 2주 뒤 잔금인데 바로 심사결과 나올까? 그리고 대출금은 집주인 계좌로 들어가? 신축 빌라라 KB시세 없으면 가능해?",
            ],
            checks=[
                ("복합 Q&A 처리", lambda t: qa_product(t) == "COMPOUND" or "COMPOUND_QA_SPLIT" in trace(t)),
                ("심사 시기 안내", lambda t: has_any(text(t), ["2주", "10영업일", "심사"])),
                ("임대인 계좌 안내", lambda t: has_any(text(t), ["임대인", "계좌", "입금"])),
                ("신축/시세 안내", lambda t: has_any(text(t), ["KB", "시세", "신축", "현장조사", "전세권리보험"])),
            ],
        ),
        Scenario(
            name="P4_02_compare_then_select_sgi_same_turn",
            objective="상품 선택 단계에서 비교 Q&A와 SGI 선택 의도가 한 턴에 섞여도 답변 후 SGI로 라우팅한다.",
            messages=[
                "서울 전세 5억 아파트이고 무주택자입니다. 계약했고 보증금 5% 냈고 개인사업자로 소득금액증명원 스크래핑 가능하고 공동임차인 아닙니다.",
                "다음",
                "1",
                "HUG랑 SGI 한도 차이가 뭐야? 나는 그래도 서울보증보험 상품으로 진행할게",
            ],
            checks=[
                ("SGI로 라우팅", lambda t: product(t) == "SGI"),
                ("상품 플로우 진입", lambda t: step(t) == "PRODUCT01"),
                ("한도 비교 답변 포함", lambda t: has_any(" ".join(text(t, i) for i in range(len(t))), ["5억", "4.5억", "한도"])),
            ],
        ),
        Scenario(
            name="P4_03_cross_product_followup_limit",
            objective="SGI 한도 질문 후 '그럼 HUG는?'을 한도 문맥의 HUG 후속질문으로 처리한다.",
            messages=[
                "전세대출 상담해줘",
                "서울보증보험 한도는 얼마야?",
                "그럼 HUG는?",
            ],
            checks=[
                ("첫 Q&A SGI", lambda t: qa_product(t, 1) == "SGI"),
                ("후속 HUG 또는 한도 문맥", lambda t: qa_product(t) == "HUG" or has_any(text(t), ["HUG", "주택도시보증"])),
                ("HUG 한도 안내", lambda t: has_any(text(t), ["4.5억", "4.5억원", "90%"])),
            ],
        ),
        Scenario(
            name="P4_04_hug_regulated_area_correction",
            objective="HUG 규제지역 질문에서 부정확한 답변 후 정정 발화를 초기화 없이 이전 step 문맥으로 처리한다.",
            messages=[
                "주택도시보증 전세대출 상담해줘",
                "서류제출 없이 대출상담",
                "네",
                "신규계약",
                "공동임차인이 아닙니다.",
                "임대인이 등기부등본상 3개월 이상 해당 주택 소유",
                "1주택자",
                "아니요, 현재도 규제지역이에요",
                "아니야, 대출신청일 기준 규제지역이 아니에요",
            ],
            checks=[
                ("HUG 유지", lambda t: product(t) == "HUG"),
                ("초기화 없음", lambda t: step(t) != "PRODUCT01"),
                ("정정 또는 다음 흐름", lambda t: has_any(text(t), ["정정", "다시", "전세물건", "대출 가능여부", "진행"]) or step(t) in {"HOUSING01", "CUSTOMER08", "CUSTOMER07_01"}),
            ],
        ),
        Scenario(
            name="P4_05_sgi_housing_terminal_correction",
            objective="SGI 기타 주택 terminal 후 연립/다세대 정정이 대상주택 조회 흐름으로 복구되는지 확인한다.",
            messages=[
                "서울보증보험 전세대출 상담해줘",
                "서류제출 없이 대출상담",
                "네",
                "네",
                "네",
                "네. 40% 이내입니다.",
                "무주택자",
                "기타 주택",
                "아니요, 연립 다세대 주택이에요. 다시 확인해주세요",
            ],
            checks=[
                ("SGI 유지", lambda t: product(t) == "SGI"),
                ("초기화 없음", lambda t: step(t) != "PRODUCT01"),
                ("주택유형 정정 반영", lambda t: has_any(text(t), ["연립", "다세대", "공시", "등기", "대출 가능여부"]) or step(t) in {"HOUSING02_02", "HOUSING03"}),
            ],
        ),
        Scenario(
            name="P4_06_hf_contract_continue_plus_income_slot",
            objective="HF 계약 단계에서 미계약 계속상담 선택과 개인사업자 소득 슬롯을 한 문장에 반영한다.",
            messages=[
                "주택금융공사 전세대출 상담해줘",
                "서류제출 없이 대출상담",
                "아직 계약 전이지만 상담은 계속할게요. 그리고 개인사업자로 소득금액증명원 스크래핑 가능해요",
            ],
            checks=[
                ("HF 유지", lambda t: product(t) == "HF"),
                ("계약 단계 탈출", lambda t: step(t) != "CUSTOMER01_01"),
                ("소득 또는 공동임차 이후 단계", lambda t: step(t) in {"CUSTOMER03_01", "CUSTOMER04", "CUSTOMER05", "CUSTOMER06", "HOUSING01"}),
            ],
        ),
        Scenario(
            name="P4_07_product_number_name_conflict_resolution",
            objective="상품 선택에서 번호와 상품명이 충돌하면 원본 option metadata의 productCode 기준으로 자연어 상품명을 우선 검증한다.",
            messages=[
                "서울 전세 5억 아파트이고 무주택자입니다. 계약했고 5% 냈고 직장인 1년 이상 재직 중이고 공동임차인 아닙니다.",
                "다음",
                "1",
                "2번으로 할게요. 아니 정확히는 주택금융공사 상품이요",
            ],
            checks=[
                ("HF로 라우팅", lambda t: product(t) == "HF"),
                ("HF PRODUCT01", lambda t: step(t) == "PRODUCT01"),
            ],
        ),
        Scenario(
            name="P4_08_no_answer_then_continue_current_step",
            objective="원본 근거 없는 금리 우대 질문에 no-answer로 답한 뒤 현재 공통조건 step을 유지한다.",
            messages=[
                "전세대출 상담해줘",
                "다음",
                "1",
                "사업장이 제주도면 SGI 금리가 0.2% 우대돼?",
            ],
            checks=[
                ("통합 유지", lambda t: product(t) == "INTEGRATED"),
                ("현재 공통조건 step 유지", lambda t: step(t) == "FS04_INTEGRATED_COMMON_CONDITION"),
                ("확인 불가 또는 원본 범위 안내", lambda t: has_any(text(t), ["확인할 수", "확정", "원본", "근거", "금리"])),
            ],
        ),
        Scenario(
            name="P4_09_hug_terminal_employee_exception_recover",
            objective="HUG 임대인 조건 미충족 terminal 후 임차인 1년 재직 예외를 말하면 HUG 흐름으로 복구되는지 본다.",
            messages=[
                "주택도시보증 전세대출 상담해줘",
                "서류제출 없이 대출상담",
                "네",
                "신규계약",
                "공동임차인이 아닙니다.",
                "어느 하나도 해당하지 않는 경우",
                "잠깐, 나는 현직장 기준 1년 이상 재직중이라 예외 가능한 경우야",
            ],
            checks=[
                ("HUG 유지", lambda t: product(t) == "HUG"),
                ("초기화 없음", lambda t: step(t) != "PRODUCT01"),
                ("예외 또는 다음 조건 반영", lambda t: has_any(text(t), ["1년", "재직", "예외", "대출 가능여부", "규제"]) or step(t) in {"CUSTOMER06", "CUSTOMER07_01", "HOUSING01"}),
            ],
        ),
        Scenario(
            name="P4_10_correction_after_product_intro_not_restart",
            objective="상품 플로우 진입 후 사용자가 첫 발화 정보를 재언급하면 PRODUCT01로 리셋하지 않고 현재 상품 흐름 슬롯으로 반영한다.",
            messages=[
                "서울에서 전세 5억짜리 아파트를 알아보고 있고, 무주택자입니다. 임대차계약은 했고 보증금 5%도 지급했어요. 직장인은 아니고 개인사업자로 소득증빙 가능합니다. 어떤 전세대출이 맞을까요?",
                "다음",
                "1",
                "공동임차인이 아닙니다.",
                "주택금융공사 상품",
                "서류제출 없이 대출상담",
                "서울 5억 아파트, 무주택, 계약했고 5% 지급했고 개인사업자 소득증빙 가능하다고 했어요",
            ],
            checks=[
                ("HF 유지", lambda t: product(t) == "HF"),
                ("PRODUCT01 리셋 없음", lambda t: step(t) != "PRODUCT01"),
                ("계약 또는 소득 이후 단계", lambda t: step(t) in {"CUSTOMER03_01", "CUSTOMER04", "CUSTOMER05", "CUSTOMER06", "HOUSING01", "LIMIT01"}),
            ],
        ),
    ]


def write_reports(results: list[dict[str, Any]]) -> tuple[Path, Path]:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = REPORT_DIR / f"qwen_phase4_scenarios_{stamp}.json"
    md_path = REPORT_DIR / f"qwen_phase4_scenarios_{stamp}.md"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    by_name: dict[str, list[dict[str, Any]]] = {}
    for item in results:
        by_name.setdefault(item["scenario"], []).append(item)

    lines = ["# Qwen Phase 4 Scenario Report", ""]
    for name, items in by_name.items():
        passed = sum(1 for item in items if item["ok"])
        lines.extend([f"## {name}", "", f"- pass: {passed}/{len(items)}"])
        lines.append(f"- objective: {items[0]['objective']}")
        for item in items:
            status = "PASS" if item["ok"] else "FAIL"
            lines.append(f"- run {item['iteration']}: {status} ({item['elapsedSec']}s)")
            failed = [check for check in item["checks"] if not check["ok"]]
            if failed:
                lines.append(f"  - failed checks: {', '.join(check['name'] for check in failed)}")
                final = item["turns"][-1]["response"] if item["turns"] else {}
                lines.append(f"  - final: {final.get('productCode')} / {final.get('stepId')} / {final.get('answerSource')}")
                message = str(final.get("message") or "").replace("\n", " ")
                lines.append(f"  - message: {message[:800]}")
        lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def main() -> None:
    filters = set(sys.argv[1:])
    selected = [scenario for scenario in scenarios() if not filters or scenario.name in filters]
    results: list[dict[str, Any]] = []
    for scenario in selected:
        for iteration in range(1, REPEAT_COUNT + 1):
            print(f"RUN {scenario.name} {iteration}/{REPEAT_COUNT}", flush=True)
            try:
                result = run_scenario(scenario, iteration)
            except Exception as exc:  # noqa: BLE001 - keep batch running.
                result = {
                    "scenario": scenario.name,
                    "objective": scenario.objective,
                    "iteration": iteration,
                    "ok": False,
                    "elapsedSec": None,
                    "error": str(exc),
                    "checks": [{"name": "exception", "ok": False, "error": str(exc)}],
                    "turns": [],
                }
            results.append(result)
            print(f"  {'PASS' if result['ok'] else 'FAIL'}", flush=True)

    json_path, md_path = write_reports(results)
    by_name: dict[str, list[dict[str, Any]]] = {}
    for item in results:
        by_name.setdefault(item["scenario"], []).append(item)
    print("\nSUMMARY")
    for name, items in by_name.items():
        passed = sum(1 for item in items if item["ok"])
        print(f"{name}: {passed}/{len(items)}")
    print(f"JSON_REPORT={json_path}")
    print(f"MD_REPORT={md_path}")


if __name__ == "__main__":
    main()
