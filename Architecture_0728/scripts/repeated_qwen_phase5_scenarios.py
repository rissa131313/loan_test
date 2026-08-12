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
            name="P5_01_multi_qa_then_hug_selection",
            objective="여러 상품 한도 Q&A와 최종 HUG 선택이 한 턴에 섞여도 질문 답변 후 HUG로 라우팅한다.",
            messages=[
                "서울 전세 5억 아파트이고 무주택자입니다. 계약했고 보증금 5% 냈고 직장인 1년 이상 재직 중이고 공동임차인 아닙니다.",
                "다음",
                "1",
                "HF 한도랑 SGI 한도 차이가 뭐야? 그래도 나는 주택도시보증 상품으로 진행할게",
            ],
            checks=[
                ("HUG로 라우팅", lambda t: product(t) == "HUG"),
                ("상품 플로우 진입", lambda t: step(t) == "PRODUCT01"),
                ("한도 Q&A 포함", lambda t: has_any(" ".join(text(t, i) for i in range(len(t))), ["2.22", "5억", "한도"])),
            ],
        ),
        Scenario(
            name="P5_02_current_answer_qa_next_slot_same_turn",
            objective="공통조건 step에서 현재 답변, Q&A, 다음 단계 슬롯이 한 턴에 섞여도 현재 답변과 Q&A를 처리하고 진행한다.",
            messages=[
                "전세대출 상담해줘",
                "다음",
                "1",
                "계약했고 보증금 5% 냈어. 그런데 대출금은 집주인 계좌로 들어가? 그리고 공동임차인은 아니야",
            ],
            checks=[
                ("통합 유지", lambda t: product(t) == "INTEGRATED"),
                ("계약 step 탈출", lambda t: step(t) != "FS04_INTEGRATED_COMMON_CONDITION"),
                ("입금 계좌 Q&A 포함", lambda t: has_any(text(t), ["임대인", "계좌", "입금"])),
            ],
        ),
        Scenario(
            name="P5_03_changed_home_ownership_before_selection",
            objective="초기 무주택이라고 말했다가 상품 선택 전 1주택으로 정정하면 추천 판정과 한도 설명에 정정된 주택보유 조건을 반영한다.",
            messages=[
                "서울 전세 5억 아파트이고 무주택자입니다. 계약했고 보증금 5% 냈고 개인사업자로 소득금액증명원 스크래핑 가능하고 공동임차인 아닙니다.",
                "다음",
                "1",
                "아니 정정할게요. 사실 부부합산 1주택자예요. 이 조건이면 서울보증보험 한도는 어떻게 돼?",
            ],
            checks=[
                ("정정 주택보유 반영", lambda t: slots(t).get("home_ownership") in {"one_house", "1house", "ONE_HOUSE"} or has_any(text(t), ["1주택"])),
                ("SGI 한도 Q&A", lambda t: has_any(text(t), ["3억", "1주택"])),
                ("초기화 없음", lambda t: step(t) != "PRODUCT01"),
            ],
        ),
        Scenario(
            name="P5_04_hf_requested_amount_limit_guard",
            objective="4억원 필요 상황에서 HF 신청 가능성을 물으면 HF 한도 2.22억원 제한을 근거로 충분하다고 과확정하지 않는다.",
            messages=[
                "서울에서 전세보증금 5억이고 대출은 4억 정도 필요해. 무주택이고 계약했고 5% 냈고 개인사업자 소득증빙 가능해.",
                "다음",
                "1",
                "주택금융공사 상품으로 4억까지 받을 수 있어?",
            ],
            checks=[
                ("HF 한도 안내", lambda t: has_any(text(t), ["2.22", "2억", "한도"])),
                ("4억 충분 과확정 방지", lambda t: not has_any(text(t), ["4억까지 가능", "4억원까지 가능", "충분히 가능"])),
                ("상담 유지", lambda t: product(t) in {"INTEGRATED", "HF"}),
            ],
        ),
        Scenario(
            name="P5_05_compound_known_and_unknown_qa",
            objective="원본 근거 없는 우대금리 질문과 답변 가능한 서류제출 질문이 복합으로 들어올 때 부분 답변과 no-answer를 분리한다.",
            messages=[
                "전세대출 상담해줘",
                "청년이면 HF 금리가 0.3% 더 우대돼? 그리고 서류는 사진이나 팩스로 제출 가능해?",
            ],
            checks=[
                ("근거 없는 금리 단정 방지", lambda t: not has_any(text(t), ["0.3% 우대", "0.3% 더 우대", "0.3% 할인"])),
                ("확인 불가 안내", lambda t: has_any(text(t), ["확인할 수", "확정", "근거", "원본"])),
                ("서류 제출 안내", lambda t: has_any(text(t), ["사진", "FAX", "팩스", "서류"])),
            ],
        ),
        Scenario(
            name="P5_06_terminal_then_switch_to_hf",
            objective="SGI 대상주택 terminal 이후 사용자가 HF로 전환하겠다고 하면 통합 초기화 대신 HF 상품 플로우로 전환한다.",
            messages=[
                "서울보증보험 전세대출 상담해줘",
                "서류제출 없이 대출상담",
                "네",
                "네",
                "네",
                "네. 40% 이내입니다.",
                "무주택자",
                "기타 주택",
                "그러면 주택금융공사 상품으로 바꿔서 볼게",
            ],
            checks=[
                ("HF로 전환", lambda t: product(t) == "HF"),
                ("HF 상품 플로우", lambda t: step(t) == "PRODUCT01"),
                ("통합 초기화 아님", lambda t: not (product(t) == "INTEGRATED" and step(t) == "PRODUCT01")),
            ],
        ),
        Scenario(
            name="P5_07_property_followup_switch_product",
            objective="신축 빌라/KB시세 Q&A 뒤 'SGI는?' 같은 짧은 후속질문이 같은 주택심사 문맥으로 이어진다.",
            messages=[
                "전세대출 상담해줘",
                "신축 빌라라 KB시세가 없으면 HF 심사 가능해?",
                "그럼 SGI는?",
            ],
            checks=[
                ("첫 Q&A HF", lambda t: qa_product(t, 1) == "HF" or has_any(text(t, 1), ["HF", "주택금융공사"])),
                ("후속 SGI 문맥", lambda t: qa_product(t) == "SGI" or has_any(text(t), ["SGI", "서울보증보험"])),
                ("주택/시세/등기 문맥 유지", lambda t: has_any(text(t), ["시세", "공시", "등기", "주택", "권리"])),
            ],
        ),
        Scenario(
            name="P5_08_compare_numbers_without_selecting",
            objective="상품 선택지 번호가 질문에 등장해도 사용자가 선택하지 않겠다고 하면 번호 선택으로 처리하지 않는다.",
            messages=[
                "전세대출 상담해줘",
                "다음",
                "1번이랑 2번 차이만 설명해줘. 아직 선택은 안 할게",
            ],
            checks=[
                ("통합 유지", lambda t: product(t) == "INTEGRATED"),
                ("상품 선택 단계 유지", lambda t: step(t) == "PRODUCT02"),
                ("상품 차이 안내", lambda t: has_any(text(t), ["HUG", "주택도시보증", "통합", "차이", "비교"])),
            ],
        ),
        Scenario(
            name="P5_09_hug_failure_then_alternative_product_request",
            objective="HUG 조건이 어려운 상황에서 '다른 상품은?'이라고 물으면 HUG terminal 반복 대신 대체 상품 탐색으로 이어진다.",
            messages=[
                "주택도시보증 전세대출 상담해줘",
                "서류제출 없이 대출상담",
                "네",
                "신규계약",
                "공동임차인이 아닙니다.",
                "어느 하나도 해당하지 않는 경우",
                "그럼 다른 상품으로 가능한 건 없어?",
            ],
            checks=[
                ("대체 상품 안내", lambda t: has_any(text(t), ["서울보증보험", "주택금융공사", "SGI", "HF", "다른", "대체"])),
                ("HUG terminal 반복 방지", lambda t: not has_all(text(t), ["어느 하나도", "불가능", "어느 하나도"])),
                ("초기 상품소개 단순 리셋 방지", lambda t: not (product(t) == "INTEGRATED" and step(t) == "PRODUCT01")),
            ],
        ),
        Scenario(
            name="P5_10_sgi_apply_warning_interrupt_then_continue",
            objective="SGI 신청 유의사항 단계에서 중간 질문을 처리한 뒤 바로 상담 신청 선택을 이어 처리한다.",
            messages=[
                "서울보증보험 전세대출 상담해줘",
                "서류제출 없이 대출상담",
                "네",
                "네",
                "네",
                "네. 40% 이내입니다.",
                "무주택자",
                "아파트",
                "서울 강남구 아파트고 KB시세 조회 가능해",
                "등기사항증명서상 권리침해 없어요",
                "금리확인",
                "상환방법",
                "다음",
                "대출금이 임대인 계좌로 들어가는 거 맞죠? 바로 상담 신청하기로 진행할게요",
            ],
            checks=[
                ("SGI 유지", lambda t: product(t) == "SGI"),
                ("임대인 계좌 Q&A 포함", lambda t: has_any(text(t), ["임대인", "계좌", "입금"])),
                ("신청 진행 또는 신청 선택 유지", lambda t: has_any(text(t), ["신청", "상담"]) and step(t) != "PRODUCT01"),
            ],
        ),
    ]


def write_reports(results: list[dict[str, Any]]) -> tuple[Path, Path]:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = REPORT_DIR / f"qwen_phase5_scenarios_{stamp}.json"
    md_path = REPORT_DIR / f"qwen_phase5_scenarios_{stamp}.md"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    by_name: dict[str, list[dict[str, Any]]] = {}
    for item in results:
        by_name.setdefault(item["scenario"], []).append(item)

    lines = ["# Qwen Phase 5 Scenario Report", ""]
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
