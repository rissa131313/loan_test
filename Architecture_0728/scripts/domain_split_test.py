"""MORTGAGE(주택담보대출) / JEONSE(전세대출: INTEGRATED/HUG/HF/SGI) Domain 분리 검증.

사용자가 요청한 CASE 1~13을 실제 FlowEngine으로 실행해 확인한다.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.data_loader import load_knowledge_base
from app.flow_engine import FlowEngine
from app.schemas import ChatSession

kb = load_knowledge_base()

results = []


def check(name, cond, detail=""):
    results.append((name, cond, detail))
    print(f"{'PASS' if cond else 'FAIL'} - {name}" + (f" :: {detail}" if detail and not cond else ""))


def new_session():
    return ChatSession(model_provider="mock")


def main() -> None:
    # ---------------- CASE 1 ----------------
    engine = FlowEngine(kb)
    s = new_session()
    r = engine.start(s, "대출 상담하고 싶어요")
    check(
        "CASE1 root menu shown",
        r.get("stepId") == "LOAN_ROOT"
        and "어떤 대출 상품을 상담하고 싶으세요" in r.get("message", "")
        and [o["label"] for o in r["options"]] == ["주택담보대출", "신한 쏠편한 전세대출"],
        r,
    )

    # ---------------- CASE 2 ----------------
    engine = FlowEngine(kb)
    s = new_session()
    r = engine.start(s, "주담대 상담하고 싶어")
    check(
        "CASE2 mortgage direct start",
        s.loan_domain == "MORTGAGE" and s.product_code == "MORTGAGE" and r.get("stepId") == "PURPOSE01",
        (s.loan_domain, s.product_code, r.get("stepId")),
    )

    # ---------------- CASE 3 ----------------
    engine = FlowEngine(kb)
    s = new_session()
    r = engine.start(s, "신한 쏠편한 전세대출 상담하고 싶어")
    check(
        "CASE3 jeonse direct start",
        s.loan_domain == "JEONSE" and r.get("stepId") == "PRODUCT01",
        (s.loan_domain, r.get("stepId")),
    )

    # ---------------- CASE 4 ----------------
    engine = FlowEngine(kb)
    s = new_session()
    engine.start(s, "주담대 상담하고 싶어")
    r = engine.reply(s, "HUG 한도 알려줘")
    check(
        "CASE4 cross-domain confirm shown (no direct HUG answer)",
        r.get("stepId") == "DOMAIN_SWITCH_CONFIRM"
        and "이동할까요" in r.get("message", "")
        and s.pending_domain_switch == "JEONSE",
        r,
    )

    # ---------------- CASE 5 ----------------
    r2 = engine.reply(s, "네")
    check(
        "CASE5 confirm switch to jeonse, mortgage state reset",
        s.loan_domain == "JEONSE"
        and s.pending_domain_switch is None
        and s.slots == {}
        and r2.get("stepId") == "PRODUCT01",
        (s.loan_domain, s.pending_domain_switch, s.slots, r2.get("stepId")),
    )

    # ---------------- CASE 6 ----------------
    engine = FlowEngine(kb)
    s = new_session()
    engine.start(s, "주담대 상담하고 싶어")
    engine.reply(s, "아파트 구입하기")
    step_before = s.current_step_id
    r = engine.reply(s, "HF 알려줘")
    check("CASE6 pre: switch prompt shown", r.get("stepId") == "DOMAIN_SWITCH_CONFIRM", r)
    r2 = engine.reply(s, "아니요")
    check(
        "CASE6 decline keeps mortgage state",
        s.loan_domain == "MORTGAGE"
        and s.pending_domain_switch is None
        and s.current_step_id == step_before
        and r2.get("stepId") == step_before,
        (s.loan_domain, s.pending_domain_switch, s.current_step_id, step_before, r2.get("stepId")),
    )

    # ---------------- CASE 7 ----------------
    engine = FlowEngine(kb)
    s = new_session()
    engine.start(s, "HUG 상담하고 싶어")
    check("CASE7 pre: jeonse/HUG start", s.loan_domain == "JEONSE" and s.product_code == "HUG", (s.loan_domain, s.product_code))
    r = engine.reply(s, "주담대 상담으로 바꿀게")
    check(
        "CASE7 cross-domain confirm shown (no direct mortgage answer)",
        r.get("stepId") == "DOMAIN_SWITCH_CONFIRM" and s.pending_domain_switch == "MORTGAGE",
        r,
    )

    # ---------------- CASE 8 ----------------
    r2 = engine.reply(s, "네")
    check(
        "CASE8 confirm switch to mortgage, jeonse state reset, PURPOSE01",
        s.loan_domain == "MORTGAGE"
        and s.product_code == "MORTGAGE"
        and s.slots == {}
        and r2.get("stepId") == "PURPOSE01",
        (s.loan_domain, s.product_code, s.slots, r2.get("stepId")),
    )

    # ---------------- CASE 9 ----------------
    # ("바꿀게" 활용형은 _PRODUCT_SWITCH_TOKENS에 추가되어 사용자 원문 그대로 검증)
    engine = FlowEngine(kb)
    s = new_session()
    engine.start(s, "HUG 상담하고 싶어")
    r = engine.reply(s, "SGI로 바꿀게")
    check(
        "CASE9 internal HUG->SGI switch stays JEONSE (not domain switch)",
        s.loan_domain == "JEONSE" and s.product_code == "SGI" and r.get("stepId") != "DOMAIN_SWITCH_CONFIRM",
        (s.loan_domain, s.product_code, r.get("stepId")),
    )

    # ---------------- CASE 10 ----------------
    engine = FlowEngine(kb)
    s = new_session()
    engine.start(s, "주담대 상담하고 싶어")
    r = engine.reply(s, "주담대 한도랑 HUG 한도 비교해줘")
    check(
        "CASE10 domain switch confirm prioritized over compare answer",
        r.get("stepId") == "DOMAIN_SWITCH_CONFIRM" and s.pending_domain_switch == "JEONSE",
        r,
    )

    # ---------------- CASE 11 ----------------
    engine = FlowEngine(kb)
    s = new_session()
    engine.start(s, "전세대출 상담하고 싶어")
    r = engine.reply(s, "주담대 LTV는 어떻게 돼?")
    check(
        "CASE11 jeonse -> mortgage LTV question triggers confirm, not direct answer",
        r.get("stepId") == "DOMAIN_SWITCH_CONFIRM" and s.pending_domain_switch == "MORTGAGE",
        r,
    )

    # ---------------- CASE 12 ----------------
    engine = FlowEngine(kb)
    s = new_session()
    engine.start(s, "주담대 상담하고 싶어")
    r = engine.reply(s, "asdkjaslkdj")
    mortgage_fallback_clean = not any(
        t in r.get("message", "") for t in ["HUG", "SGI", "HF", "서울보증", "주택도시보증", "주택금융공사"]
    )
    check(
        "CASE12 mortgage fallback never mentions HUG/HF/SGI/INTEGRATED",
        mortgage_fallback_clean and s.loan_domain == "MORTGAGE",
        r,
    )

    # ---------------- CASE 13 ----------------
    engine = FlowEngine(kb)
    s = new_session()
    engine.start(s, "전세대출 상담하고 싶어")
    r = engine.reply(s, "asdkjaslkdj")
    jeonse_fallback_clean = "주택담보대출" not in r.get("message", "") and "mortgage" not in r.get("message", "").lower()
    check(
        "CASE13 jeonse fallback never mentions mortgage",
        jeonse_fallback_clean and s.loan_domain == "JEONSE",
        r,
    )

    # ---------------- CASE 14 (추가): MORTGAGE 전용 Q&A(Q&A_mortgage_loan.json) ----------------
    engine = FlowEngine(kb)
    s = new_session()
    engine.start(s, "주담대 상담하고 싶어")
    step_before = s.current_step_id
    r = engine.reply(s, "LTV는 어떻게 계산돼?")
    check(
        "CASE14 mortgage QA answers from Q&A_mortgage_loan.json and returns to current step",
        r.get("metadata", {}).get("mortgageQa", {}).get("id") is not None
        and s.current_step_id == step_before
        and "LTV" in r.get("message", ""),
        r,
    )

    print()
    total = len(results)
    passed = sum(1 for _, ok, _ in results if ok)
    print(f"domain_split_test: {passed}/{total} passed")
    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
