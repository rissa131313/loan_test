from __future__ import annotations

import json
import sys
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable


BASE_URL = "http://127.0.0.1:8011"
PROVIDER = "qwen"
REPEAT_COUNT = 5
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
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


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
        except Exception as exc:  # noqa: BLE001 - keep test evidence.
            error = str(exc)
        checks.append({"name": name, "ok": ok, "error": error})

    return {
        "scenario": scenario.name,
        "objective": scenario.objective,
        "iteration": iteration,
        "sessionId": session_id,
        "ok": all(check["ok"] for check in checks),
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
    trace = metadata.get("trace") or []
    return {
        "productCode": response.get("productCode"),
        "stepId": response.get("stepId"),
        "answerSource": metadata.get("answerSource"),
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


def trace(turns: list[Turn], index: int = -1) -> list[str]:
    return [str(event.get("stage") or "") for event in turns[index].response.get("metadata", {}).get("trace", [])]


def slots(turns: list[Turn], index: int = -1) -> dict[str, Any]:
    return dict(turns[index].response.get("metadata", {}).get("slots") or {})


def options(turns: list[Turn], index: int = -1) -> set[str]:
    return {str(item.get("label") or "") for item in turns[index].response.get("options") or []}


def has_any(value: str, needles: list[str]) -> bool:
    return any(needle in value for needle in needles)


def has_all(value: str, needles: list[str]) -> bool:
    return all(needle in value for needle in needles)


def scenarios() -> list[Scenario]:
    product_options = {"주택도시보증 상품", "서울보증보험 상품", "주택금융공사 상품"}
    return [
        Scenario(
            name="E01_full_prefill_should_skip_to_product_select",
            objective="첫 발화에 계약, 보증금, 소득, 공동임차, 주택보유, 주택유형이 모두 있을 때 통합상담 진입 후 누락 질문을 최소화한다.",
            messages=[
                "서울 전세 5억짜리 아파트이고 무주택자입니다. 임대차계약 했고 보증금 5% 지급했고, 공동임차인은 아니에요. 개인사업자이고 소득금액증명원 스크래핑 가능합니다. 세 상품 중 뭐가 맞을까요?",
                "다음",
                "쏠편한 전세대출 통합 상담",
            ],
            checks=[
                ("상품 선택 단계 도달", lambda t: step(t) == "INTEGRATED_PRODUCT_SELECT"),
                ("계약/소득/공동임차 재질문 없음", lambda t: step(t) not in {"FS04_INTEGRATED_COMMON_CONDITION", "INTEGRATED_EMPLOYMENT_INCOME", "INTEGRATED_CO_TENANT"}),
                ("상품 선택지 유지", lambda t: product_options.issubset(options(t))),
            ],
        ),
        Scenario(
            name="E02_employment_step_multi_slot_fill",
            objective="재직·소득 단계에서 사용자가 소득 조건과 공동임차인 여부를 한 문장에 말하면 다음 공동임차인 질문을 스킵할 수 있어야 한다.",
            messages=[
                "전세대출 상담해줘",
                "다음",
                "1",
                "1",
                "개인사업자고 소득금액증명원 스크래핑 가능하고 공동임차인은 아니야",
            ],
            checks=[
                ("공동임차인 단계 스킵", lambda t: step(t) != "INTEGRATED_CO_TENANT"),
                ("소득/공동임차 슬롯 반영", lambda t: slots(t).get("employment_type") == "business_owner" and slots(t).get("co_tenant") is False),
                ("다음 조건 단계로 진행", lambda t: step(t) in {"INTEGRATED_HOME_OWNERSHIP", "INTEGRATED_HOUSING_TYPE", "INTEGRATED_PRODUCT_SELECT"}),
            ],
        ),
        Scenario(
            name="E03_co_tenant_step_multi_slot_fill",
            objective="공동임차인 단계에서 주택보유와 주택유형까지 함께 말하면 후속 질문을 줄인다.",
            messages=[
                "서울 전세 5억 아파트고 계약했고 보증금 5% 냈어요. 개인사업자이고 소득금액증명원 스크래핑 가능합니다.",
                "다음",
                "1",
                "공동임차인 아니고 무주택자야. 아파트야.",
            ],
            checks=[
                ("주택보유 질문 스킵", lambda t: step(t) != "INTEGRATED_HOME_OWNERSHIP"),
                ("공동임차/주택보유/주택유형 슬롯 반영", lambda t: slots(t).get("co_tenant") is False and slots(t).get("home_ownership") == "무주택" and slots(t).get("housing_type") == "아파트"),
                ("상품선택 또는 이후 단계", lambda t: step(t) in {"INTEGRATED_HOUSING_TYPE", "INTEGRATED_PRODUCT_SELECT"}),
            ],
        ),
        Scenario(
            name="E04_product_select_qa_and_choice_same_message",
            objective="상품 선택 단계에서 Q&A와 선택 의도가 한 문장에 같이 있을 때 답변 후 선택까지 처리한다.",
            messages=[
                "서울에서 전세 5억짜리 아파트를 알아보고 있고, 무주택자입니다. 임대차계약은 했고 보증금 5%도 지급했습니다. 개인사업자이고 소득금액증명원 스크래핑 가능합니다. 어떤 상품이 맞나요?",
                "다음",
                "1",
                "공동임차인이 아닙니다",
                "HF 한도는 얼마야? 그래도 주택금융공사 상품으로 진행할게",
            ],
            checks=[
                ("HF 상품으로 라우팅", lambda t: product(t) == "HF"),
                ("HF PRODUCT01 도달", lambda t: step(t) == "PRODUCT01"),
                ("한도 또는 HF 답변 포함", lambda t: has_any(text(t), ["2.22", "주택금융공사", "HF"])),
            ],
        ),
        Scenario(
            name="E05_compound_no_answer_plus_known_qa",
            objective="복합질의 안에 원본근거 없는 질문과 답변 가능한 질문이 섞여도 각각 분리 처리한다.",
            messages=[
                "전세대출 상담해줘",
                "다음",
                "1",
                "HF 금리가 0.2% 더 낮아지는 조건이 있어? 그리고 서류는 팩스로 내도 돼?",
            ],
            checks=[
                ("복합 trace 또는 Q&A trace", lambda t: "COMPOUND_QA_SPLIT" in trace(t) or "QA_NO_ANSWER" in trace(t)),
                ("금리 우대는 확인불가", lambda t: has_any(text(t), ["확인할 수 있는 근거", "확인되지", "확정해 안내하지"])),
                ("서류/팩스 답변 포함", lambda t: has_any(text(t), ["서류", "FAX", "팩스", "제출"])),
            ],
        ),
        Scenario(
            name="E06_contract_step_qa_and_slot_same_message",
            objective="계약/5% 확인 단계에서 이미 답한 슬롯과 Q&A가 한 문장에 섞이면 Q&A 후 슬롯도 반영한다.",
            messages=[
                "전세대출 상담해줘",
                "다음",
                "1",
                "계약했고 보증금 5% 냈어. 그런데 대출금은 임대인 계좌로 바로 들어가?",
            ],
            checks=[
                ("계약 단계에서 벗어남", lambda t: step(t) != "FS04_INTEGRATED_COMMON_CONDITION"),
                ("계약 슬롯 반영", lambda t: slots(t).get("contract_status") == "contracted" and slots(t).get("paid_deposit_5_percent") is True),
                ("계좌 Q&A 답변 포함", lambda t: has_any(text(t), ["임대인", "계좌", "입금"])),
            ],
        ),
        Scenario(
            name="E07_product_choice_correction_phrase",
            objective="상품 선택 단계에서 '2번 말고 3번' 같은 정정형 선택을 자연스럽게 처리한다.",
            messages=[
                "서울 전세 5억 아파트이고 무주택자입니다. 계약했고 5% 냈고 개인사업자 소득금액증명원 스크래핑 가능, 공동임차인 아닙니다.",
                "다음",
                "1",
                "2번 말고 3번, 서울보증보험이 나을 것 같아",
            ],
            checks=[
                ("SGI 라우팅", lambda t: product(t) == "SGI"),
                ("SGI PRODUCT01 도달", lambda t: step(t) == "PRODUCT01"),
                ("초기화 없음", lambda t: "쏠편한 전세대출은 보증기관" not in text(t)),
            ],
        ),
        Scenario(
            name="E08_hug_new_villa_qa_and_choice_same_message",
            objective="신축 빌라 Q&A와 HUG 선택 의도가 함께 있을 때 답변 후 HUG 상품으로 진행한다.",
            messages=[
                "서울 전세 4억 신축 빌라이고 무주택자입니다. 계약했고 5% 냈고 직장인으로 1년 이상 재직 중이고 공동임차인 아닙니다.",
                "다음",
                "1",
                "신축 빌라라 KB시세가 없는데 심사 가능해? HUG로 진행하고 싶어",
            ],
            checks=[
                ("HUG 라우팅", lambda t: product(t) == "HUG"),
                ("HUG PRODUCT01 도달", lambda t: step(t) == "PRODUCT01"),
                ("신축/권리보험 안내 포함", lambda t: has_any(text(t), ["전세권리보험", "신축", "권리관계"])),
            ],
        ),
        Scenario(
            name="E09_hf_flow_contract_income_recall",
            objective="HF 상품 플로우에서 계약/5%/소득 조건을 한 문장으로 재언급하면 중복 질문을 줄인다.",
            messages=[
                "주택금융공사 전세대출 상담해줘",
                "서류제출 없이 대출상담",
                "계약했고 보증금 5% 냈고 개인사업자고 소득금액증명원 스크래핑 가능해",
            ],
            checks=[
                ("HF 유지", lambda t: product(t) == "HF"),
                ("계약 단계에서 진행", lambda t: step(t) != "CUSTOMER01_01"),
                ("소득 단계 또는 이후 도달", lambda t: step(t) in {"CUSTOMER03_01", "HOUSING01", "CUSTOMER04", "CUSTOMER05_01", "CUSTOMER06_01", "CUSTOMER07"}),
            ],
        ),
        Scenario(
            name="E10_hug_choice_with_condition_statement",
            objective="상품 선택 단계에서 HUG 조건 확인 문장과 선택 의도가 섞여도 HUG로 진행한다.",
            messages=[
                "서울 전세 5억 아파트이고 무주택자입니다. 계약했고 5% 냈고 직장인으로 1년 이상 재직 중이고 공동임차인 아닙니다.",
                "다음",
                "1",
                "주택도시보증 상품은 공동임차인이면 안 된다면서? 나는 공동임차인이 아니니까 HUG로 할게",
            ],
            checks=[
                ("HUG 라우팅", lambda t: product(t) == "HUG"),
                ("HUG PRODUCT01 도달", lambda t: step(t) == "PRODUCT01"),
                ("공동임차 조건 혼선 없음", lambda t: "공동임차인입니다" not in text(t)),
            ],
        ),
    ]


def write_reports(results: list[dict[str, Any]]) -> tuple[Path, Path]:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = REPORT_DIR / f"qwen_edge_scenarios_{stamp}.json"
    md_path = REPORT_DIR / f"qwen_edge_scenarios_{stamp}.md"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    by_name: dict[str, list[dict[str, Any]]] = {}
    for item in results:
        by_name.setdefault(item["scenario"], []).append(item)

    lines = ["# Qwen Edge Scenario Report", ""]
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
                lines.append(f"  - message: {message[:700]}")
        lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def main() -> None:
    filters = set(sys.argv[1:])
    selected_scenarios = [scenario for scenario in scenarios() if not filters or scenario.name in filters]
    results: list[dict[str, Any]] = []
    for scenario in selected_scenarios:
        for iteration in range(1, REPEAT_COUNT + 1):
            print(f"RUN {scenario.name} {iteration}/{REPEAT_COUNT}", flush=True)
            try:
                result = run_scenario(scenario, iteration)
            except Exception as exc:  # noqa: BLE001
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
