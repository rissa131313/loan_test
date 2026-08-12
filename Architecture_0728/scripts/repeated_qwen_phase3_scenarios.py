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
    product_options = {"주택도시보증 상품", "서울보증보험 상품", "주택금융공사 상품"}
    return [
        Scenario(
            name="P3_01_compare_officetel_product_scope",
            objective="오피스텔 전세 질의를 상품 선택으로 오인하지 않고 COMPARE/COMMON Q&A로 답변한다.",
            messages=[
                "전세대출 상담해줘",
                "오피스텔을 전세로 구할 건데 세 상품 중 어떤 상품이 가능해?",
            ],
            checks=[
                ("통합 흐름 유지", lambda t: product(t) == "INTEGRATED"),
                ("상품 선택으로 라우팅하지 않음", lambda t: step(t) == "PRODUCT01"),
                ("오피스텔 관련 답변", lambda t: "오피스텔" in text(t)),
                ("Q&A product scope", lambda t: qa_product(t) in {"COMPARE", "COMMON"}),
            ],
        ),
        Scenario(
            name="P3_02_compare_short_lease_period",
            objective="6개월 단기 전세 질의에서 상품별 대출기간 차이를 비교 Q&A로 답변한다.",
            messages=[
                "전세대출 상담해줘",
                "대출 기간이 6개월짜리 단기 전세면 어떤 상품이 가능해?",
            ],
            checks=[
                ("상품 라우팅 안 됨", lambda t: product(t) == "INTEGRATED"),
                ("기간 비교 Q&A", lambda t: qa_product(t) in {"COMPARE", "COMMON"} or qa_intent(t) in {"상품비교", "기간문의", "확인요청"}),
                ("6개월 또는 기간 안내", lambda t: has_any(text(t), ["6개월", "12개월", "36개월", "기간"])),
            ],
        ),
        Scenario(
            name="P3_03_contextual_followup_sgi_limit",
            objective="SGI 한도 질문 이후 '1주택자는?' 후속질문을 SGI 문맥으로 해석한다.",
            messages=[
                "전세대출 상담해줘",
                "서울보증보험 한도는 얼마야?",
                "그럼 1주택자는?",
            ],
            checks=[
                ("첫 Q&A SGI", lambda t: qa_product(t, 1) == "SGI"),
                ("후속도 SGI 또는 한도 문맥", lambda t: qa_product(t) == "SGI" or "SGI" in text(t)),
                ("1주택 한도 안내", lambda t: has_any(text(t), ["1주택", "3억", "3억원"])),
            ],
        ),
        Scenario(
            name="P3_04_sgi_financial_burden_calculation_option",
            objective="SGI 금융비용부담률 단계에서 계산 필요 선택이 초기화 없이 같은 SGI 흐름에서 처리된다.",
            messages=[
                "서울보증보험 전세대출 상담해줘",
                "서류제출 없이 대출상담",
                "네",
                "네",
                "네",
                "계산이 필요합니다.",
            ],
            checks=[
                ("SGI 유지", lambda t: product(t) == "SGI"),
                ("초기화 없음", lambda t: step(t) != "PRODUCT01"),
                ("금융비용부담률 또는 다음 조건", lambda t: has_any(text(t), ["금융비용부담", "주택 수", "부부합산", "40%"])),
            ],
        ),
        Scenario(
            name="P3_05_hug_owner_condition_first_buyer",
            objective="HUG 임대인 소유조건에서 최초 수분양자 예외를 선택하면 terminal로 빠지지 않는다.",
            messages=[
                "주택도시보증 전세대출 상담해줘",
                "서류제출 없이 대출상담",
                "네",
                "신규계약",
                "공동임차인이 아닙니다.",
                "임대인이 신규 분양아파트의 최초 수분양자(분양받은 사람) 경우",
                "다음",
            ],
            checks=[
                ("HUG 유지", lambda t: product(t) == "HUG"),
                ("terminal 아님", lambda t: step(t) not in {"CUSTOMER05_04", "CUSTOMER04_02"}),
                ("주택보유 또는 이후 조건 진행", lambda t: step(t) in {"CUSTOMER06", "CUSTOMER07_01", "HOUSING01"}),
            ],
        ),
        Scenario(
            name="P3_06_hug_owner_condition_none_terminal_recover",
            objective="HUG 임대인 조건 미충족 terminal 후 다른 상품 안내 요청이 초기화가 아니라 통합 라우터로 이어진다.",
            messages=[
                "주택도시보증 전세대출 상담해줘",
                "서류제출 없이 대출상담",
                "네",
                "신규계약",
                "공동임차인이 아닙니다.",
                "어느 하나도 해당하지 않는 경우",
                "다른 전세대출 안내해줘",
            ],
            checks=[
                ("통합 또는 HUG 유지", lambda t: product(t) in {"INTEGRATED", "HUG"}),
                ("초기 상품소개로 리셋 안 됨", lambda t: not (product(t) == "HUG" and step(t) == "PRODUCT01")),
                ("다른 상품 안내 또는 선택지", lambda t: has_any(text(t), ["다른", "상품", "전세대출", "선택"]) or product_options.issubset(options(t))),
            ],
        ),
        Scenario(
            name="P3_07_hf_housing_api_already_confirmed",
            objective="HF HOUSING01에서 이미 확인했다는 선택을 API 조회 질문으로 오인하지 않고 다음 단계로 진행한다.",
            messages=[
                "주택금융공사 전세대출 상담해줘",
                "서류제출 없이 대출상담",
                "네",
                "개인사업자로 소득금액증명원 스크래핑이 가능해요.",
                "다음",
                "공동임차인이 아닙니다.",
                "무주택자",
                "이미 확인했습니다. 다음 단계로 진행할게요",
            ],
            checks=[
                ("HF 유지", lambda t: product(t) == "HF"),
                ("HOUSING01에서 진행", lambda t: step(t) != "HOUSING01"),
                ("대출신청 전 확인 또는 한도 단계", lambda t: has_any(text(t), ["시세조회", "대출신청 전", "대출 한도", "한도"])),
            ],
        ),
        Scenario(
            name="P3_08_sgi_other_housing_terminal",
            objective="SGI 주택유형에서 기타 주택 선택 시 대상 주택 아님 terminal을 원본대로 안내한다.",
            messages=[
                "서울보증보험 전세대출 상담해줘",
                "서류제출 없이 대출상담",
                "네",
                "네",
                "네",
                "네. 40% 이내입니다.",
                "무주택자",
                "기타 주택",
            ],
            checks=[
                ("SGI 유지", lambda t: product(t) == "SGI"),
                ("기타 주택 terminal", lambda t: step(t) == "HOUSING02_03" or has_any(text(t), ["대상 주택이 아닙니다", "다른 전세대출"])),
                ("초기화 없음", lambda t: "서울보증보험의 보증서로 전월세자금을 지원" not in text(t)),
            ],
        ),
        Scenario(
            name="P3_09_rate_before_screening_no_overpromise",
            objective="기본금리 사전 확인 질문에 실제 금리 확정처럼 답하지 않는다.",
            messages=[
                "전세대출 상담해줘",
                "기본금리는 신청 전에 미리 알 수 있나요?",
            ],
            checks=[
                ("Q&A 처리", lambda t: "QA_INTERLUDE" in trace(t)),
                ("금리 확정 금지", lambda t: not has_any(text(t), ["확정 금리는", "금리는 3.", "금리는 4."])),
                ("심사 또는 실제 조건 안내", lambda t: has_any(text(t), ["심사", "확인", "실제", "금리"])),
            ],
        ),
        Scenario(
            name="P3_10_common_after_loan_change_situation",
            objective="대출 후 전입/실거주/추가 주택 취득 같은 유의사항을 공통 Q&A로 답변한다.",
            messages=[
                "전세대출 상담해줘",
                "대출 받고 나서 전입신고를 안 하거나 집을 한 채 더 사면 어떻게 돼?",
            ],
            checks=[
                ("Q&A 처리", lambda t: "QA_INTERLUDE" in trace(t)),
                ("유의사항 또는 COMMON", lambda t: qa_product(t) in {"COMMON", "COMPARE"} or qa_intent(t) == "유의사항"),
                ("상환 또는 전입/주택취득 안내", lambda t: has_any(text(t), ["전입", "실거주", "상환", "주택"])),
            ],
        ),
    ]


def write_reports(results: list[dict[str, Any]]) -> tuple[Path, Path]:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = REPORT_DIR / f"qwen_phase3_scenarios_{stamp}.json"
    md_path = REPORT_DIR / f"qwen_phase3_scenarios_{stamp}.md"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    by_name: dict[str, list[dict[str, Any]]] = {}
    for item in results:
        by_name.setdefault(item["scenario"], []).append(item)

    lines = ["# Qwen Phase 3 Scenario Report", ""]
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
