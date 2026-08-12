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


def post(path: str, payload: dict[str, Any], timeout: int = 150) -> dict[str, Any]:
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
    data = post(f"/sessions/{session_id}/messages", {"message": message})
    return data["response"]


def text(turns: list[Turn], index: int = -1) -> str:
    return str(turns[index].response.get("message") or "")


def step(turns: list[Turn], index: int = -1) -> str:
    return str(turns[index].response.get("stepId") or "")


def product(turns: list[Turn], index: int = -1) -> str:
    return str(turns[index].response.get("productCode") or "")


def options(turns: list[Turn], index: int = -1) -> set[str]:
    return {str(item.get("label") or "") for item in turns[index].response.get("options") or []}


def trace_stages(turns: list[Turn], index: int = -1) -> list[str]:
    return [str(event.get("stage") or "") for event in turns[index].response.get("metadata", {}).get("trace", [])]


def answer_source(turns: list[Turn], index: int = -1) -> str:
    return str(turns[index].response.get("metadata", {}).get("answerSource") or "")


def has_any(value: str, needles: list[str]) -> bool:
    return any(needle in value for needle in needles)


def has_all(value: str, needles: list[str]) -> bool:
    return all(needle in value for needle in needles)


def summarize_response(response: dict[str, Any]) -> dict[str, Any]:
    metadata = response.get("metadata") or {}
    trace = metadata.get("trace") or []
    qa = metadata.get("qa") or {}
    return {
        "productCode": response.get("productCode"),
        "stepId": response.get("stepId"),
        "answerSource": metadata.get("answerSource"),
        "traceStages": [event.get("stage") for event in trace],
        "qaMatched": qa.get("matchedQuestion"),
        "options": [item.get("label") for item in response.get("options") or []],
        "message": response.get("message"),
    }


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
        except Exception as exc:  # noqa: BLE001 - report test predicate failures.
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


def scenarios() -> list[Scenario]:
    product_options = {"주택도시보증 상품", "서울보증보험 상품", "주택금융공사 상품"}
    return [
        Scenario(
            name="01_business_owner_hf_not_overconfirmed",
            objective="단순 소득증빙 가능을 HF 소득금액증명원 스크래핑 가능으로 과확정하지 않는다.",
            messages=[
                "서울에서 전세 5억짜리 아파트를 알아보고 있고, 무주택자입니다. 임대차계약은 했고 보증금 5%도 지급했어요. 직장인은 아니고 개인사업자로 소득증빙 가능합니다. 어떤 전세대출이 맞을까요?",
                "다음",
                "1",
                "공동임차인이 아닙니다",
                "개인사업자인데 HF도 신청할 수 있어?",
            ],
            checks=[
                ("HF 조건부 답변", lambda t: has_any(text(t), ["소득금액증명원 스크래핑", "스크래핑 가능 여부"])),
                ("HF 가능 후보 아님", lambda t: "HF: 가능 후보" not in text(t)),
                ("상품선택 단계 복귀", lambda t: step(t) == "INTEGRATED_PRODUCT_SELECT"),
            ],
        ),
        Scenario(
            name="02_business_owner_scraping_hf_condition_satisfied",
            objective="소득금액증명원 스크래핑 가능을 명시하면 HF 소득 조건을 추가확인으로 남기지 않는다.",
            messages=[
                "서울에서 전세 5억짜리 아파트를 알아보고 있고, 무주택자입니다. 임대차계약은 했고 보증금 5%도 지급했습니다. 개인사업자이고 소득금액증명원 스크래핑 가능합니다. 어떤 상품이 맞나요?",
                "다음",
                "1",
                "공동임차인이 아닙니다",
            ],
            checks=[
                ("상품선택 도달", lambda t: step(t) == "INTEGRATED_PRODUCT_SELECT"),
                ("HF 스크래핑 추가확인 없음", lambda t: "HF는 개인사업자의 경우 소득금액증명원 스크래핑 가능 여부 확인" not in text(t)),
                ("HF 한도 제한 안내", lambda t: "HF" in text(t) and "2.22" in text(t)),
            ],
        ),
        Scenario(
            name="03_account_qa_then_option",
            objective="중간 Q&A 후 현재 선택지 단계로 복귀하고 다음 선택지를 정상 처리한다.",
            messages=[
                "전세대출 상담해줘",
                "다음",
                "1",
                "1",
                "2",
                "전세대출금은 내 통장으로 들어와, 집주인 통장으로 바로 들어가?",
                "공동임차인이 아닙니다",
            ],
            checks=[
                ("Q&A는 공동임차인 단계에서 발생", lambda t: step(t, -2) == "INTEGRATED_CO_TENANT"),
                ("임대인 계좌 답변", lambda t: has_any(text(t, -2), ["임대인", "계좌", "입금"])),
                ("후속 선택지 정상 진행", lambda t: step(t) == "INTEGRATED_HOME_OWNERSHIP"),
            ],
        ),
        Scenario(
            name="04_compound_qa_split",
            objective="복합질의를 sub-query로 분해해 각각 검색하고 현재 단계로 복귀한다.",
            messages=[
                "전세대출 상담해줘",
                "다음",
                "1",
                "나 2주 뒤 잔금 치르고 들어가야한 상황인데 바로 심사결과 나올까? 그리고 신축 빌라라 KB시세가 없으면 심사 가능해?",
            ],
            checks=[
                ("복합 trace 존재", lambda t: "COMPOUND_QA_SPLIT" in trace_stages(t) and "SUB_QA_RETRIEVAL" in trace_stages(t)),
                ("심사시기 답변", lambda t: has_any(text(t), ["2주", "10영업일"])),
                ("신축 빌라 답변", lambda t: has_any(text(t), ["국토교통부 공시", "전세권리보험", "현장조사"])),
            ],
        ),
        Scenario(
            name="05_hf_product_flow_prefilled_income",
            objective="통합상담에서 명시한 스크래핑 가능 조건이 HF 상품 플로우 진입 후 소득 단계를 통과해 주택 확인 단계로 이어진다.",
            messages=[
                "서울에서 전세 5억짜리 아파트를 알아보고 있고, 무주택자입니다. 임대차계약은 했고 보증금 5%도 지급했습니다. 개인사업자이고 소득금액증명원 스크래핑 가능합니다. 어떤 상품이 맞나요?",
                "다음",
                "1",
                "공동임차인이 아닙니다",
                "주택금융공사 상품",
                "서류제출 없이 대출상담",
                "서울에서 전세 5억짜리 아파트를 알아보고 있고, 무주택자입니다. 임대차계약은 했고 보증금 5%도 지급했고 소득금액증명원 스크래핑 가능하다고 했는데",
            ],
            checks=[
                ("HF 플로우 유지", lambda t: product(t) == "HF"),
                ("소득 확인 단계 이후로 진행", lambda t: step(t) in {"CUSTOMER03_01", "CUSTOMER04", "CUSTOMER05_01", "CUSTOMER06_01", "CUSTOMER06_02", "CUSTOMER07", "HOUSING01"}),
                ("주택 확인 또는 소득 확인 안내", lambda t: has_any(text(t), ["재직 또는 소득 확인", "시세 조회", "전세물건 정보"])),
            ],
        ),
        Scenario(
            name="06_hug_regulated_area_correction",
            objective="잘못 선택한 규제지역 답변을 초기화 없이 정정한다.",
            messages=[
                "주택도시보증 전세대출 상담해줘",
                "서류제출 없이 대출상담",
                "네",
                "신규계약",
                "공동임차인이 아닙니다",
                "무주택자",
                "아니요, 현재도 규제지역이에요",
                "아니야 규제지역이 아닌 것 같아. 잘못 답변함",
            ],
            checks=[
                ("HUG 유지", lambda t: product(t) == "HUG"),
                ("초기 상품소개로 리셋 안 됨", lambda t: step(t) != "PRODUCT01"),
                ("정정 trace 또는 안내", lambda t: has_any(json.dumps(t[-1].response.get("metadata", {}), ensure_ascii=False), ["correction", "정정"]) or has_any(text(t), ["정정", "다시"])),
            ],
        ),
        Scenario(
            name="07_terminal_fallback_no_reset",
            objective="터미널/부적합 이후 애매한 입력이 통합상담 초기화로 새지 않는다.",
            messages=[
                "서울보증보험 전세대출 상담해줘",
                "다음",
                "네",
                "아니요",
                "강남 상가 아파트",
            ],
            checks=[
                ("SGI 유지", lambda t: product(t) == "SGI"),
                ("터미널 또는 동일 흐름 유지", lambda t: step(t) != "PRODUCT01"),
                ("초기화 방지 안내", lambda t: has_any(text(t), ["초기화하지", "같은 단계", "상담을 이어"])),
            ],
        ),
        Scenario(
            name="08_product_condition_isolation",
            objective="상품별 조건 질문이 서로 섞이지 않고 각 상품 근거로 답변된다.",
            messages=[
                "전세대출 상담해줘",
                "SGI는 금융비용부담률 봐?",
                "HUG는 신축 빌라면 뭐 확인해야 해?",
                "HF는 공동임차인도 가능해?",
            ],
            checks=[
                ("SGI 금융비용부담률", lambda t: "금융비용부담" in text(t, 1)),
                ("HUG 전세권리보험 또는 권리관계", lambda t: has_any(text(t, 2), ["전세권리보험", "권리관계", "소유기간"])),
                ("HF 공동임차인 불가", lambda t: has_all(text(t, 3), ["HF", "공동임차"]) and has_any(text(t, 3), ["불가능", "취급이 불가", "취급 불가"])),
            ],
        ),
        Scenario(
            name="09_number_in_question_not_option_selection",
            objective="질문 속 숫자 1번/2번을 즉시 상품 선택으로 오인하지 않는다.",
            messages=[
                "서울에서 전세 5억짜리 아파트를 알아보고 있고, 무주택자입니다. 임대차계약은 했고 보증금 5%도 지급했어요. 개인사업자이고 소득금액증명원 스크래핑 가능합니다. 어떤 상품이 맞나요?",
                "다음",
                "1",
                "공동임차인이 아닙니다",
                "2주 뒤 잔금인데 1번 상품이 나을까 2번 상품이 나을까?",
            ],
            checks=[
                ("통합상품선택 유지", lambda t: product(t) == "INTEGRATED" and step(t) == "INTEGRATED_PRODUCT_SELECT"),
                ("상품 라우팅 안 됨", lambda t: product(t) not in {"HUG", "SGI"}),
                ("선택지 유지", lambda t: product_options.issubset(options(t))),
            ],
        ),
        Scenario(
            name="10_unknown_rate_benefit_no_hallucination",
            objective="원본에 없는 금리 우대 질문은 엉뚱한 source를 붙이지 않고 확인 불가로 처리한다.",
            messages=[
                "전세대출 상담해줘",
                "다음",
                "1",
                "내 사업장이 제주도에 있는데 서울 전세집이면 HF 금리가 0.2% 더 낮아져?",
            ],
            checks=[
                ("0.2 우대 단정 없음", lambda t: "0.2%" not in text(t) or has_any(text(t), ["확인되지", "원본 상담 데이터", "확정"])),
                ("구체 우대 단정 없음", lambda t: not has_any(text(t), ["더 낮아집니다", "우대됩니다", "낮아져요"])),
                ("규제지역 오검색 없음", lambda t: "규제 대상 지역" not in text(t)),
                ("확인불가 안내", lambda t: has_any(text(t), ["확인되지", "원본 상담 데이터 범위", "근거가 없습니다", "확정하기 어렵"])),
            ],
        ),
    ]


def write_reports(results: list[dict[str, Any]]) -> tuple[Path, Path]:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = REPORT_DIR / f"qwen_repeated_scenarios_{stamp}.json"
    md_path = REPORT_DIR / f"qwen_repeated_scenarios_{stamp}.md"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    by_name: dict[str, list[dict[str, Any]]] = {}
    for item in results:
        by_name.setdefault(item["scenario"], []).append(item)

    lines = ["# Qwen Repeated Scenario Report", ""]
    for name, items in by_name.items():
        passed = sum(1 for item in items if item["ok"])
        lines.extend([f"## {name}", "", f"- pass: {passed}/{len(items)}"])
        for item in items:
            status = "PASS" if item["ok"] else "FAIL"
            failed = [check for check in item["checks"] if not check["ok"]]
            lines.append(f"- run {item['iteration']}: {status} ({item['elapsedSec']}s)")
            if failed:
                lines.append(f"  - failed checks: {', '.join(check['name'] for check in failed)}")
                last = item["turns"][-1]["response"]
                lines.append(f"  - final: {last['productCode']} / {last['stepId']} / {last['answerSource']}")
                lines.append(f"  - message: {str(last['message']).replace(chr(10), ' ')[:500]}")
        lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def main() -> None:
    filters = set(sys.argv[1:])
    results: list[dict[str, Any]] = []
    for scenario in scenarios():
        if filters and scenario.name not in filters:
            continue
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
