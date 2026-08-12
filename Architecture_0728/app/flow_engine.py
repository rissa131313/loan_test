from __future__ import annotations

import difflib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import asdict
from typing import Any

from .answer_generator import AnswerGenerator
from .data_loader import (
    KnowledgeBase,
    domain_for_product_code,
    infer_entry_section,
    infer_loan_domain,
    infer_product_code,
    message_mentions_domain,
)
from .eligibility import evaluate_products, rank_products
from .llm_clients import build_llm_client
from .nlu import NLUService
from .policy_loader import PolicyPack
from .qa_index import QAIndex
from .schemas import ChatSession, ChatTurn


class FlowError(RuntimeError):
    pass


class MissingProductFlow(FlowError):
    def __init__(self, product_code: str, file_name: str | None = None):
        self.product_code = product_code
        self.file_name = file_name
        super().__init__(f"{product_code} flow is missing")


# ===== 상담 Domain 분리 (MORTGAGE ↔ JEONSE) =====
# LOAN_ROOT: 최초 진입 시 Domain을 고르지 못한(모호한) 경우 노출하는 합성(가상) 스텝.
# DOMAIN_SWITCH_CONFIRM: 다른 Domain 의도가 감지되어 전환 확인을 대기 중인 합성 스텝.
# 두 스텝 모두 어떤 product_json에도 속하지 않으며, kb.get_product()/_find_step()을 거치지 않는다.
LOAN_ROOT_STEP_ID = "LOAN_ROOT"
DOMAIN_SWITCH_CONFIRM_STEP_ID = "DOMAIN_SWITCH_CONFIRM"
MORTGAGE_PRODUCT_CODE = "MORTGAGE"
DOMAIN_LABELS = {"MORTGAGE": "주택담보대출", "JEONSE": "신한 쏠편한 전세대출"}
LOAN_ROOT_OPTIONS = (
    {"label": "주택담보대출", "domain": "MORTGAGE"},
    {"label": "신한 쏠편한 전세대출", "domain": "JEONSE"},
)

INTEGRATED_COMMON_CONDITION_STEP_ID = "FS04_INTEGRATED_COMMON_CONDITION"
INTEGRATED_EMPLOYMENT_STEP_ID = "INTEGRATED_EMPLOYMENT_INCOME"
INTEGRATED_CO_TENANT_STEP_ID = "INTEGRATED_CO_TENANT"
INTEGRATED_HOME_OWNERSHIP_STEP_ID = "INTEGRATED_HOME_OWNERSHIP"
INTEGRATED_REGULATED_AREA_STEP_ID = "INTEGRATED_REGULATED_AREA"
INTEGRATED_HOUSING_TYPE_STEP_ID = "INTEGRATED_HOUSING_TYPE"
INTEGRATED_PRODUCT_SELECT_STEP_ID = "INTEGRATED_PRODUCT_SELECT"
INTEGRATED_INELIGIBLE_STEP_ID = "INTEGRATED_HOME_OWNERSHIP_INELIGIBLE"
QA_MATCH_MIN_SCORE = 0.42

QA_CATEGORY_SECTIONS = {
    "대출대상": ["PRODUCT", "CUSTOMER"],
    "신청조건": ["CUSTOMER", "PRODUCT", "HOUSING", "APPLY"],
    "대출한도": ["LIMIT", "CUSTOMER"],
    "대출금리": ["RATE"],
    "필요서류": ["APPLY", "PRODUCT"],
    "대출기간": ["LIMIT"],
    "유의사항": ["APPLY", "RATE", "HOUSING"],
    "부적합사유": ["CUSTOMER", "HOUSING"],
    "상품비교": ["LIMIT", "PRODUCT", "CUSTOMER"],
    "절차문의": ["APPLY", "PRODUCT"],
}

QA_INTENT_SECTIONS = {
    "시기확인": ["APPLY"],
    "임대인관련": ["APPLY"],
    "서류확인": ["APPLY", "PRODUCT"],
    "한도산정": ["LIMIT", "CUSTOMER"],
    "금리확인": ["RATE"],
    "기간문의": ["LIMIT"],
    "예외확인": ["HOUSING", "CUSTOMER", "APPLY"],
    "절차문의": ["APPLY", "HOUSING", "PRODUCT"],
}

TEST_API_RESULTS = {
    "KB시세조회": {
        "sourcePath": "SystemPrompt.txt section 8 테스트용 시세조회 처리",
        "content": (
            "**KB시세조회 결과**\n\n"
            "강남상가아파트, 주상복합 94세대 (53년차), 39.01~159.41m², "
            "투기지역용적률 387.2311%, 건폐율 59.2333%, 강남구 압구정로2길 46\n\n"
            "시세 : 계약일 2026.01.26 월세, 공급/전용면적 65B/65m², 동/층 3층, "
            "갱신 5,000만/80만원"
        ),
    },
    "국토교통부 공시 공동주택가격 조회": {
        "sourcePath": "SystemPrompt.txt section 9 SGI 테스트용 공시가격 조회 처리",
        "content": (
            "**국토교통부 공시 공동주택가격 조회 결과**\n\n"
            "대상: OO빌라 1동 101호 (서울특별시 OO구 OO동), 전용면적 59.8㎡\n"
            "공시가격: 245,000,000원 (2026년 기준)"
        ),
    },
    "신한은행 간편 계산기": {
        "sourcePath": "테스트용 신한은행 간편 계산기(금융비용부담률) 처리 - 외부 연동 대체 목업",
        "content": (
            "**신한은행 간편 계산기 연동 결과**\n\n"
            "입력하신 정보를 바탕으로 금융비용부담률을 자동 계산했습니다.\n"
            "- 연간 총소득: 42,000,000원\n"
            "- 연간 대출이자(예상): 13,440,000원\n"
            "- 금융비용부담률: 약 32.0% (기준: 40% 이내)\n\n"
            "계산 결과 금융비용부담률이 40% 이내로 확인되어 해당 요건을 충족합니다."
        ),
    },
}

INTEGRATED_VIRTUAL_STEPS = {
    INTEGRATED_EMPLOYMENT_STEP_ID: {
        "section": "CUSTOMER",
        "type": "question",
        "answerSource": "combined-json:employment-income",
        "sourcePath": "HF CUSTOMER02_01 + SGI CUSTOMER02 재직/소득 조건",
        "message": "상품별 재직·소득 조건 확인을 위해 현재 재직 또는 소득 증빙 유형을 선택해주세요.",
        "options": [
            {"label": "1년 이상 재직중인 직장인이에요."},
            {"label": "개인사업자로 소득금액증명원 스크래핑이 가능해요."},
            {"label": "둘 다 해당하지 않아요."},
        ],
    },
    INTEGRATED_CO_TENANT_STEP_ID: {
        "section": "CUSTOMER",
        "type": "question",
        "answerSource": "combined-json:co-tenant",
        "sourcePath": "HUG CUSTOMER03_01/03_02, HF CUSTOMER04 공동임차인 선택지",
        "message": "다음은 공동임차인 여부를 확인하겠습니다.",
        "options": [
            {"label": "공동임차인이 아닙니다."},
            {"label": "공동임차인입니다."},
        ],
    },
    INTEGRATED_HOME_OWNERSHIP_STEP_ID: {
        "section": "CUSTOMER",
        "type": "question",
        "answerSource": "combined-json:common-home-ownership",
        "sourcePath": "HUG/SGI/HF combined CUSTOMER 주택보유수 공통 문구",
        "message": "세대주와 세대원을 포함한 부부의 주택 수가 무주택이거나 1주택 이하여야 대출 신청이 가능합니다. 다주택자(2주택 이상)는 대출이 불가능합니다. 부부합산 주택보유수를 선택해주세요!",
        "options": [
            {"label": "무주택자"},
            {"label": "1주택자"},
            {"label": "2주택자"},
        ],
    },
    INTEGRATED_REGULATED_AREA_STEP_ID: {
        "section": "CUSTOMER",
        "type": "question",
        "answerSource": "combined-json:regulated-area",
        "sourcePath": "HUG/SGI/HF CUSTOMER 규제지역 확인 공통 문구",
        "message": "보유한 주택 구입시점에 소재지가 규제 대상 지역이었으나 대출신청일 현재 규제 대상 지역이 아닌가요?",
        "options": [
            {"label": "네, 대출신청일 기준 규제지역이 아니에요."},
            {"label": "아니요, 현재도 규제지역이에요"},
        ],
    },
    INTEGRATED_HOUSING_TYPE_STEP_ID: {
        "section": "HOUSING",
        "type": "question",
        "answerSource": "combined-json:housing-type",
        "sourcePath": "SGI HOUSING01 주택 유형 및 API 분기",
        "message": "아파트, 연립, 다세대 주택은 시세 및 등기사항증명서(등기부등본) 조회를 통해 즉시 대출 가능여부 확인이 가능해요! 신청하시려는 전세 물건의 주택 유형을 선택해 주세요. 단, (가)압류, 질권설정 등 권리침해가 있는 경우 신청이 불가합니다.",
        "options": [
            {"label": "아파트", "apiCall": {"name": "KB시세조회"}},
            {"label": "연립, 다세대", "apiCall": {"name": "국토교통부 공시 공동주택가격 조회"}},
            {"label": "기타 주택"},
        ],
    },
    INTEGRATED_PRODUCT_SELECT_STEP_ID: {
        "section": "PRODUCT",
        "type": "question",
        "answerSource": "system-prompt:product-selection",
        "sourcePath": "SystemPrompt.txt section 5 상품 선택 질문",
        "message": "어떤 상품으로 신청을 진행하시겠어요?",
        "options": [
            {"label": "주택도시보증 상품", "routingType": "productFlow", "productCode": "HUG", "targetEntryStepId": "PRODUCT01"},
            {"label": "서울보증보험 상품", "routingType": "productFlow", "productCode": "SGI", "targetEntryStepId": "PRODUCT01"},
            {"label": "주택금융공사 상품", "routingType": "productFlow", "productCode": "HF", "targetEntryStepId": "PRODUCT01"},
        ],
    },
}


class FlowEngine:
    def __init__(self, kb: KnowledgeBase):
        self.kb = kb
        self.nlu = NLUService(kb)
        self.answer_generator = AnswerGenerator(kb.system_prompt, kb.fewshot)
        self.qa_index = QAIndex(kb)
        self.policy = PolicyPack()
        self._slot_validations: list[dict[str, Any]] = kb.spec_overlay.get("slotValidation", [])

    def start(
        self,
        session: ChatSession,
        message: str = "전세대출 상담해줘",
        model_provider: str | None = None,
    ) -> dict[str, Any]:
        # ===== Domain 판별을 상품/NLU 판별보다 먼저 수행 =====
        # MORTGAGE(주택담보대출)와 JEONSE(전세대출: INTEGRATED/HUG/HF/SGI)는 완전히 분리된 상담
        # 영역이므로, 최초 진입 시 먼저 메시지에서 Domain을 확정할 수 있는지 확인하고
        # 그 다음에야 각 Domain 내부의 진입 로직(NLU/entry_section 등)을 태운다.
        if model_provider:
            session.model_provider = self.nlu._normalize_provider(model_provider)

        domain_hint = infer_loan_domain(message)
        if domain_hint == "MORTGAGE":
            return self._start_mortgage(session, message)
        if domain_hint == "JEONSE":
            return self._start_jeonse(session, message)
        # 상품을 명확히 판별할 수 없으면(예: "대출 상담하고 싶어요") 최초 진입 선택 화면을 보여준다.
        return self._emit_loan_root(session, message)

    def _start_jeonse(
        self,
        session: ChatSession,
        message: str = "전세대출 상담해줘",
    ) -> dict[str, Any]:
        # ===== 기존 JEONSE(전세대출: INTEGRATED/HUG/HF/SGI) 진입 로직. 동작은 이전과 완전히 동일. =====
        session.loan_domain = "JEONSE"
        session.pending_domain_switch = None

        # 상품 자료에 없는 정보(육아휴직·신용불량·외국인 등)는 NLU가 억지 매핑하기 전에
        # 범주별 확정불가 안내 + 상담원 연결로 핸드오프한다.
        oos_category, oos_matched = self._out_of_scope_category(message)
        if oos_category:
            return self._emit_out_of_scope_handoff(session, message, oos_category, oos_matched)

        analysis = self.nlu.analyze(
            message,
            session.model_provider,
            known_slots=session.slots,
        )
        self._merge_slots(session, self._validated_nlu_slots(analysis.slots, message))
        self._merge_slots(session, self._price_lookup_slots(message, session))

        product_code = analysis.product_hint or infer_product_code(message)
        if product_code != "INTEGRATED" and not self.kb.product_exists(product_code):
            raise MissingProductFlow(product_code, f"{product_code}_combined.json")

        session.product_code = product_code if self.kb.product_exists(product_code) else "INTEGRATED"
        entry_section = analysis.entry_section or infer_entry_section(message)
        relation_flow = self._relation_flow_for_entry(session.product_code, entry_section)
        step_id = self._entry_step_id(session.product_code, entry_section, relation_flow)
        session.current_step_id = step_id
        session.is_terminal = False
        session.flow_state = {
            "entrySection": entry_section,
            "sectionOrder": (relation_flow or {}).get("sectionOrder") or [],
            "redirectMessage": (relation_flow or {}).get("redirectMessage"),
            "redirectShown": False,
        }
        session.history.append(
            ChatTurn(
                role="user",
                content=message,
                metadata={
                    "entrySection": entry_section,
                    "nlu": self._analysis_metadata(analysis),
                },
            )
        )

        # 상품 추천 요청이거나, 자기 상황(조건)을 제시했으면 PRODUCT01 메뉴를 건너뛰고
        # 통합 조건 확인 플로우로 직접 진입한다. (단순 설명/비교 요청은 제외)
        nlu_slots = self._validated_nlu_slots(analysis.slots, message)
        if (session.product_code == "INTEGRATED"
                and step_id == "PRODUCT01"
                and (self._looks_like_product_recommendation(message)
                     or self._describes_conditions(nlu_slots, message))):
            missing = [code for code in ("HUG", "SGI", "HF") if not self.kb.product_exists(code)]
            if not missing:
                session.current_step_id = self._next_integrated_step(session.slots)
                recap = self._build_slot_recap_prefix(nlu_slots) if nlu_slots else ""
                if session.current_step_id == INTEGRATED_INELIGIBLE_STEP_ID:
                    session.is_terminal = True
                    payload = self._emit_integrated_ineligible(
                        session,
                        decision={
                            "phase": "product_recommendation_start",
                            "selectedProduct": "INTEGRATED",
                            "matchedNextStepId": session.current_step_id,
                            "slotStore": session.slots,
                        },
                    )
                else:
                    payload = self._emit_integrated_virtual_step(
                        session,
                        decision={
                            "phase": "product_recommendation_start",
                            "selectedProduct": "INTEGRATED",
                            "matchedNextStepId": session.current_step_id,
                            "slotStore": session.slots,
                        },
                    )
                if recap:
                    self._prepend_message_prefix(payload, recap, session)
                return payload

        if session.product_code == "INTEGRATED" and step_id == "PRODUCT01":
            # 첫 메시지가 상품명 오타(SIG, HG 등)면 어떤 상품인지 먼저 확인한다.
            typo_product = self._typo_product_in_message(message)
            if typo_product:
                step = self._find_step(self.kb.get_product(session.product_code), step_id)
                if self._is_product_selection_step(step):
                    return self._emit_product_typo_confirmation(
                        session, step, typo_product, is_overview=self._looks_like_product_overview_request(message)
                    )

            # 오타가 아닌 상품 설명/비교 요청이면 기본 메뉴 대신 상세 비교로 답한다.
            if self._looks_like_product_overview_request(message):
                overview_payload = self._emit_start_product_overview(session, message, analysis)
                if overview_payload:
                    return overview_payload

        return self._emit_current_step(
            session,
            analysis,
            decision={
                "phase": "start",
                "entrySection": entry_section,
                "selectedProduct": session.product_code,
                "nextStepId": step_id,
                "sectionOrder": session.flow_state.get("sectionOrder"),
                "slotStore": session.slots,
            },
        )

    # ===== MORTGAGE(주택담보대출) Domain =====
    # JEONSE와 달리 eligibility/QA-index/answer_generator의 상품비교 로직을 전혀 타지 않는,
    # mortgage_combined.json의 relation/flow 데이터만으로 구동되는 별도의 단순 진행 경로다.
    # (JEONSE 쪽 typo-보정/상품전환/eligibility 등은 절대 호출하지 않는다.)

    def _start_mortgage(self, session: ChatSession, message: str) -> dict[str, Any]:
        session.loan_domain = "MORTGAGE"
        session.pending_domain_switch = None
        session.product_code = MORTGAGE_PRODUCT_CODE
        if not self.kb.product_exists(MORTGAGE_PRODUCT_CODE):
            raise MissingProductFlow(MORTGAGE_PRODUCT_CODE, "mortgage_combined.json")
        product = self.kb.get_product(MORTGAGE_PRODUCT_CODE)
        session.current_step_id = self._first_step_for_section(product, "PURPOSE")
        session.slots = {}
        session.flow_state = {}
        session.is_terminal = False
        session.history.append(ChatTurn(role="user", content=message, metadata={"loanDomain": "MORTGAGE"}))
        return self._emit_current_step(
            session,
            decision={"phase": "start_mortgage", "loanDomain": "MORTGAGE", "entryStepId": session.current_step_id},
        )

    def _reply_mortgage(self, session: ChatSession, message: str) -> dict[str, Any]:
        if session.is_terminal:
            session.history.append(ChatTurn(role="user", content=message))
            return self._repeat_step(
                session,
                "현재 주택담보대출 상담이 종료된 상태예요. 새로 상담을 시작하시려면 말씀해 주세요.",
            )

        qa_payload = self._try_answer_mortgage_qa(session, message)
        if qa_payload:
            return qa_payload

        session.history.append(ChatTurn(role="user", content=message))
        product = self.kb.get_product(MORTGAGE_PRODUCT_CODE)
        step = self._find_step(product, session.current_step_id or "")
        next_step_id = self._resolve_next_step(product, step, message, session)
        if not next_step_id:
            return self._repeat_step(session, "선택하신 내용을 정확히 확인하기 어렵습니다. 원하시는 항목을 번호로 선택해주세요.")
        session.current_step_id = next_step_id
        return self._emit_current_step(
            session,
            decision={
                "phase": "mortgage_reply",
                "previousStepId": step.get("stepId"),
                "matchedNextStepId": next_step_id,
            },
        )

    # MORTGAGE Q&A 최소 신뢰 점수. JEONSE의 QA_MATCH_MIN_SCORE(0.42)와 별개로,
    # MORTGAGE는 자체 140문항 데이터셋 하나만 두고 검색하므로 오탐 방지를 위해 다소 보수적으로 잡는다.
    MORTGAGE_QA_MIN_SCORE = 0.6

    def _try_answer_mortgage_qa(self, session: ChatSession, message: str) -> dict[str, Any] | None:
        # Q&A_mortgage_loan.json(qa_index.search_mortgage_qa)만 조회한다. JEONSE의
        # qa_docs/source_docs/fewshot/eligibility는 여기서 절대 참조하지 않는다.
        if self._looks_like_current_option(session, message) and not self._looks_like_qa_question(message):
            return None
        if not self._looks_like_qa_question(message):
            return None
        matches = self.qa_index.search_mortgage_qa(message, limit=1)
        if not matches or matches[0].get("score", 0.0) < self.MORTGAGE_QA_MIN_SCORE:
            return None
        match = matches[0]

        session.history.append(
            ChatTurn(
                role="user",
                content=message,
                metadata={"mortgageQa": {"matchedId": match.get("id"), "score": match.get("score")}},
            )
        )
        current_payload = self._current_step_payload_without_history(session)
        payload = current_payload
        echo_text = message if len(message) <= 48 else message[:45] + "..."
        question_echo = f'"{echo_text}"에 대해 확인해드릴게요.\n\n'
        payload["message"] = (
            f"{question_echo}{match['answer']}\n\n상담은 이어서 현재 단계부터 계속 진행하겠습니다.\n\n{current_payload['message']}"
        )
        payload["metadata"]["mortgageQa"] = match
        payload["metadata"]["trace"].insert(
            0,
            {
                "stage": "MORTGAGE_QA_INTERLUDE",
                "summary": "MORTGAGE 전용 Q&A(Q&A_mortgage_loan.json)에서만 검색해 답변한 뒤 현재 step으로 복귀",
                "data": {"matchedId": match.get("id"), "score": match.get("score")},
            },
        )
        session.history.append(ChatTurn(role="assistant", content=payload["message"], metadata=payload["metadata"]))
        return payload

    # ===== 최초 진입 Domain 선택 화면 (LOAN_ROOT) =====
    # 어떤 product_json에도 속하지 않는 합성 스텝이라 kb.get_product()/_find_step()을 거치지 않는다.

    def _emit_loan_root(self, session: ChatSession, message: str | None, *, repeat: bool = False) -> dict[str, Any]:
        session.loan_domain = None
        session.pending_domain_switch = None
        session.current_step_id = LOAN_ROOT_STEP_ID
        session.is_terminal = False
        session.flow_state = {}
        text = "어떤 대출 상품을 상담하고 싶으세요?"
        if repeat:
            text = f"원하시는 상담을 정확히 확인하지 못했어요. {text}"
        options = [{"label": item["label"]} for item in LOAN_ROOT_OPTIONS]
        metadata = {
            "productCode": None,
            "modelProvider": session.model_provider,
            "loanDomain": None,
            "stepId": LOAN_ROOT_STEP_ID,
            "section": "LOAN_ROOT",
            "type": "select",
            "trace": [
                {
                    "stage": "LOAN_ROOT",
                    "summary": "최초 진입 시 Domain(MORTGAGE/JEONSE)을 메시지에서 판별할 수 없어 선택 화면을 노출",
                    "data": {"repeat": repeat},
                }
            ],
        }
        payload = {
            "sessionId": session.session_id,
            "productCode": None,
            "stepId": LOAN_ROOT_STEP_ID,
            "section": "LOAN_ROOT",
            "type": "select",
            "message": text,
            "options": options,
            "isTerminal": False,
            "metadata": metadata,
        }
        if message is not None:
            session.history.append(ChatTurn(role="user", content=message))
        session.history.append(ChatTurn(role="assistant", content=text, metadata=metadata))
        return payload

    def _handle_loan_root_reply(self, session: ChatSession, message: str) -> dict[str, Any]:
        normalized = message.strip().lower()
        chosen_domain = None
        for idx, item in enumerate(LOAN_ROOT_OPTIONS, start=1):
            if self._matches_option(normalized, item["label"], idx):
                chosen_domain = item["domain"]
                break
        if not chosen_domain:
            return self._emit_loan_root(session, message, repeat=True)
        session.history.append(ChatTurn(role="user", content=message))
        if chosen_domain == "MORTGAGE":
            return self._start_mortgage(session, "주택담보대출 상담해줘")
        return self._start_jeonse(session, "전세대출 상담해줘")

    # ===== Domain 전환(Domain Switch) =====
    # 다른 Domain 의도가 감지되면 절대 즉시 전환하지 않고, 반드시
    # (1) 감지 -> (2) 확인 메시지 노출 -> (3) 사용자 동의/거절 확인 -> (4) 동의 시 State 초기화 후
    # 새 Domain을 처음부터 시작 / 거절 시 이전 상담을 그대로 유지, 순서로 처리한다.

    _DOMAIN_SWITCH_AFFIRMATIVE_TOKENS = (
        "네", "예", "응", "좋아", "동의", "이동", "바꿔", "바꿀래", "변경", "옮길", "옮겨", "그래", "ok", "yes",
    )
    # 부정 토큰을 긍정 토큰보다 먼저 검사한다. "안 바꿀게"처럼 부정 표현 안에 "바꿔/바꿀"이 포함된
    # 경우를 긍정으로 잘못 인식하지 않도록, "안바꿀"/"안바꾸" 같은 부정 복합패턴을 명시적으로 포함한다.
    _DOMAIN_SWITCH_NEGATIVE_TOKENS = (
        "아니", "싫어", "그대로", "유지", "계속", "안바꿀", "안바꾸", "취소", "no",
    )

    def _domain_switch_intent(self, message: str) -> str | None:
        compact = re.sub(r"[^0-9a-z가-힣]+", "", message.strip().lower())
        if not compact:
            return None
        if compact in {"1", "1번"}:
            return "accept"
        if compact in {"2", "2번"}:
            return "decline"
        if any(token in compact for token in self._DOMAIN_SWITCH_NEGATIVE_TOKENS):
            return "decline"
        if any(token in compact for token in self._DOMAIN_SWITCH_AFFIRMATIVE_TOKENS):
            return "accept"
        return None

    def _detect_cross_domain_target(self, session: ChatSession, message: str) -> str | None:
        if not session.loan_domain:
            return None
        other_domain = "JEONSE" if session.loan_domain == "MORTGAGE" else "MORTGAGE"
        if message_mentions_domain(message, other_domain):
            return other_domain
        return None

    def _domain_switch_prompt_text(self, current_domain: str, target_domain: str) -> tuple[str, list[dict[str, str]]]:
        current_label = DOMAIN_LABELS.get(current_domain, current_domain)
        target_label = DOMAIN_LABELS.get(target_domain, target_domain)
        text = (
            f"현재 {current_label} 상담을 진행 중이에요.\n\n"
            f"{target_label} 상담으로 이동할까요?\n"
            "상담을 변경하면 현재 입력한 대출 정보는 초기화되며,\n"
            f"{target_label} 정보를 처음부터 다시 입력해야 합니다."
        )
        options = [
            {"label": f"{target_label} 상담으로 이동"},
            {"label": f"{current_label} 상담 계속"},
        ]
        return text, options

    def _domain_switch_payload(self, session: ChatSession, text: str, options: list[dict[str, str]]) -> dict[str, Any]:
        metadata = {
            "productCode": session.product_code,
            "modelProvider": session.model_provider,
            "loanDomain": session.loan_domain,
            "pendingDomainSwitch": session.pending_domain_switch,
            "stepId": DOMAIN_SWITCH_CONFIRM_STEP_ID,
            "section": "DOMAIN_SWITCH",
            "type": "confirm",
            "trace": [
                {
                    "stage": "DOMAIN_SWITCH_PROMPT",
                    "summary": "다른 Domain 의도 감지 → 즉시 전환하지 않고 상담 전환 확인을 노출",
                    "data": {"from": session.loan_domain, "to": session.pending_domain_switch},
                }
            ],
        }
        payload = {
            "sessionId": session.session_id,
            "productCode": session.product_code,
            "stepId": DOMAIN_SWITCH_CONFIRM_STEP_ID,
            "section": "DOMAIN_SWITCH",
            "type": "confirm",
            "message": text,
            "options": options,
            "isTerminal": False,
            "metadata": metadata,
        }
        session.history.append(ChatTurn(role="assistant", content=text, metadata=metadata))
        return payload

    def _begin_domain_switch(self, session: ChatSession, message: str, target_domain: str) -> dict[str, Any]:
        # (1) 다른 Domain 의도 감지 → (2) 확인 메시지 노출. 아직 어떤 State도 변경/초기화하지 않고
        # 되돌릴 수 있도록 현재 위치를 previous_*에 스냅샷으로만 남긴다.
        session.previous_step_id = session.current_step_id
        session.previous_product_code = session.product_code
        session.previous_slots = dict(session.slots)
        session.previous_flow_state = dict(session.flow_state or {})
        session.previous_is_terminal = session.is_terminal

        current_domain = session.loan_domain
        session.pending_domain_switch = target_domain
        session.current_step_id = DOMAIN_SWITCH_CONFIRM_STEP_ID
        session.is_terminal = False

        session.history.append(ChatTurn(role="user", content=message))
        text, options = self._domain_switch_prompt_text(current_domain, target_domain)
        return self._domain_switch_payload(session, text, options)

    def _handle_domain_switch_reply(self, session: ChatSession, message: str) -> dict[str, Any]:
        intent = self._domain_switch_intent(message)
        target_domain = session.pending_domain_switch

        if intent == "accept":
            # (3) 동의 확인 → (4) 이전 Domain State/Slot 완전 초기화 → (5) 새 Domain을 처음부터 시작.
            # previous_* 스냅샷도 함께 비워, 이전 상담에서 수집한 정보가 새 상담의 조건 판단에
            # 재사용되지 않도록 한다.
            session.history.append(ChatTurn(role="user", content=message))
            session.pending_domain_switch = None
            session.slots = {}
            session.flow_state = {}
            session.is_terminal = False
            session.current_step_id = None
            session.previous_step_id = None
            session.previous_product_code = None
            session.previous_slots = {}
            session.previous_flow_state = {}
            session.previous_is_terminal = False
            if target_domain == "MORTGAGE":
                return self._start_mortgage(session, "주택담보대출 상담해줘")
            return self._start_jeonse(session, "전세대출 상담해줘")

        if intent == "decline":
            # 전환 거절 시 이전 상담 상태를 그대로 복원한다. loan_domain/product_code/slots/
            # flow_state/is_terminal 어느 것도 변경되지 않은 것과 동일한 결과가 되어야 한다.
            session.history.append(ChatTurn(role="user", content=message))
            session.pending_domain_switch = None
            session.current_step_id = session.previous_step_id
            session.product_code = session.previous_product_code or session.product_code
            session.slots = session.previous_slots or {}
            session.flow_state = session.previous_flow_state or {}
            session.is_terminal = session.previous_is_terminal
            session.previous_step_id = None
            session.previous_product_code = None
            session.previous_slots = {}
            session.previous_flow_state = {}
            session.previous_is_terminal = False
            return self._emit_current_step(session, decision={"phase": "domain_switch_declined"})

        # 동의/거절 어느 쪽도 아니면 State를 바꾸지 않고 확인 질문만 다시 보여준다.
        session.history.append(ChatTurn(role="user", content=message))
        current_domain = session.loan_domain
        text, options = self._domain_switch_prompt_text(current_domain, target_domain)
        text = f"동의 여부를 정확히 확인하지 못했어요. {text}"
        return self._domain_switch_payload(session, text, options)

    def reply(self, session: ChatSession, message: str) -> dict[str, Any]:
        # ===== Domain 게이트: 상품/NLU 판별보다 먼저 실행 =====
        # 레거시 세션 호환: loan_domain 필드가 없던(이번 변경 이전에 저장된) 세션이 이미
        # 진행 중이면 product_code로 domain을 역추정한다. 새 세션은 start()에서 항상
        # loan_domain을 명시적으로 설정하므로 이 경로를 타지 않는다.
        if not session.loan_domain and session.current_step_id and session.current_step_id != LOAN_ROOT_STEP_ID:
            session.loan_domain = domain_for_product_code(session.product_code) or "JEONSE"

        if session.current_step_id == LOAN_ROOT_STEP_ID:
            return self._handle_loan_root_reply(session, message)

        if session.pending_domain_switch:
            return self._handle_domain_switch_reply(session, message)

        cross_domain_target = self._detect_cross_domain_target(session, message)
        if cross_domain_target:
            return self._begin_domain_switch(session, message, cross_domain_target)

        if session.loan_domain == "MORTGAGE":
            return self._reply_mortgage(session, message)

        # ===== 이하 JEONSE(전세대출: INTEGRATED/HUG/HF/SGI) 기존 로직. 변경 없음. =====
        # 상품 확인(오타/설명 후 진행) 대기 중이면, 사용자의 예/아니오 응답을 정정 처리보다 먼저
        # 처리한다. ("아니요, 다시 선택할게요"가 정정 핸들러에 먼저 잡혀 현재 스텝을 반복하던 문제 방지)
        pending_confirm = (session.flow_state or {}).get("pendingProductConfirm")
        if pending_confirm:
            confirm_payload = self._handle_product_typo_confirmation(session, message, pending_confirm)
            if confirm_payload:
                return confirm_payload

        pending_start_confirm = (session.flow_state or {}).get("pendingProductStartConfirm")
        if pending_start_confirm:
            start_payload = self._handle_product_start_confirm(session, message, pending_start_confirm)
            if start_payload:
                return start_payload

        correction_payload = self._handle_correction_reply(session, message)
        if correction_payload:
            return correction_payload

        price_input_target = (session.flow_state or {}).get("priceInputTarget")
        if price_input_target:
            return self._handle_price_input(session, message, price_input_target)

        dont_know_payload = self._handle_dont_know(session, message)
        if dont_know_payload:
            return dont_know_payload

        if session.is_terminal:
            terminal_correction_payload = self._handle_terminal_correction_reply(session, message)
            if terminal_correction_payload:
                return terminal_correction_payload
            terminal_payload = self._handle_terminal_reply(session, message)
            if terminal_payload:
                return terminal_payload
            qa_payload = self._try_answer_qa(session, message)
            if qa_payload:
                return qa_payload
            return self._repeat_terminal_step(
                session,
                message,
                "현재 단계에서는 아래 선택지 중 하나로 답해주세요. 상담을 초기화하지 않고 같은 단계에서 이어갑니다.",
            )

        if not session.current_step_id:
            return self.start(session, message)

        # 상품 자료에 없는 정보(육아휴직·신용불량·외국인 등)를 입력하면, 현재 답변으로
        # 오처리하지 않고 범주별 확정불가 안내 + 상담원 연결로 핸드오프한다.
        oos_category, oos_matched = self._out_of_scope_category(message)
        if oos_category:
            return self._emit_out_of_scope_handoff(session, message, oos_category, oos_matched)

        # 상담 도중 다른 상품으로 전환 요청("HUG로 상담할래" 등)이 들어오면, 현재 답변으로
        # 흘려보내지 않고 해당 상품 플로우로 전환한다. 이미 수집한 슬롯(session.slots)은
        # 지우지 않으므로, 전환 후 _advance_known_steps가 동일 조건 질문을 자동 스킵한다.
        switch_product = self._explicit_product_switch(message, current_product_code=session.product_code)
        if switch_product:
            switch_payload = self._route_to_product_flow(
                session,
                message,
                switch_product,
                phase="mid_flow_explicit_product_switch",
                previous_step_id=session.current_step_id,
            )
            if switch_payload:
                return switch_payload

        # 오타/유사표기로 다른 상품 전환을 요청한 경우(예: "HUF로 다시 진행")는 바로 전환하지 않고
        # "혹시 HF 말씀이신가요?" 확인을 먼저 띄운다. 확인(네) 시 _route_to_product_flow로 전환되며
        # 슬롯은 유지되므로 동일 조건 질문은 자동 스킵된다.
        typo_switch_product = self._typo_product_switch_in_message(
            message, current_product_code=session.product_code
        )
        if typo_switch_product:
            typo_step = {}
            if not self._is_integrated_virtual_step(session.current_step_id):
                typo_step = self._find_step(
                    self.kb.get_product(session.product_code), session.current_step_id
                ) or {}
            return self._emit_product_typo_confirmation(session, typo_step, typo_switch_product)

        if not self._is_integrated_virtual_step(session.current_step_id):
            api_input_step = self._find_step(
                self.kb.get_product(session.product_code), session.current_step_id
            )
            if self._is_api_input_step(api_input_step):
                return self._reply_api_input_step(session, message, api_input_step)

        if self._looks_like_product_recommendation(message):
            rec_payload = self._handle_product_recommendation(session, message)
            if rec_payload:
                return rec_payload

        qa_step_action = None
        if self._looks_like_qa_question(message):
            qa_step_action = self._apply_current_step_answer_before_qa(session, message)

        qa_payload = self._try_answer_qa(session, message)
        if qa_payload:
            if qa_step_action:
                self._prepend_trace_event(
                    qa_payload,
                    {
                        "stage": "TURN_ACTION_PREPROCESS",
                        "summary": "Q&A 인터럽트와 함께 들어온 현재 step 답변/선택을 먼저 state에 반영",
                        "data": qa_step_action,
                    },
                )
            return qa_payload

        if qa_step_action and qa_step_action.get("consumedTurn"):
            if self._is_integrated_virtual_step(session.current_step_id):
                payload = self._build_integrated_virtual_payload(
                    session,
                    decision={
                        "phase": "turn_action_preprocessed",
                        "source": "NLU action preprocess",
                        "slotStore": session.slots,
                    },
                )
            else:
                product = self.kb.get_product(session.product_code)
                step = self._find_step(product, session.current_step_id or "")
                payload = self._step_payload(
                    session,
                    step,
                    decision={
                        "phase": "turn_action_preprocessed",
                        "source": "NLU action preprocess",
                        "slotStore": session.slots,
                    },
                )
            self._prepend_trace_event(
                payload,
                {
                    "stage": "TURN_ACTION_PREPROCESS",
                    "summary": "현재 턴의 선택/라우팅을 먼저 처리했고 같은 메시지를 새 step 입력으로 재사용하지 않음",
                    "data": qa_step_action,
                },
            )
            session.history.append(ChatTurn(role="assistant", content=payload["message"], metadata=payload["metadata"]))
            return payload

        if self._is_integrated_virtual_step(session.current_step_id):
            return self._reply_integrated_virtual_step(session, message)

        session.history.append(ChatTurn(role="user", content=message))
        product = self.kb.get_product(session.product_code)
        step = self._find_step(product, session.current_step_id)
        analysis = self.nlu.analyze(
            message,
            session.model_provider,
            current_step=step,
            known_slots=session.slots,
        )
        slot_analysis = self._slot_analysis_for_current_step(session, message, step, analysis)
        nlu_slots = self._validated_nlu_slots(analysis.slots, message)
        slot_nlu_slots = self._validated_nlu_slots(slot_analysis.slots, message)
        self._merge_slots(session, nlu_slots)
        self._merge_slots(session, slot_nlu_slots)
        self._merge_slots(session, self._price_lookup_slots(message, session))
        resolver_message = str(analysis.option_index) if analysis.option_index else message
        self._merge_slots(session, self._slots_from_step_answer(step, resolver_message))
        session.history[-1].metadata["nlu"] = self._analysis_metadata(analysis)
        if slot_analysis is not analysis:
            session.history[-1].metadata["slotNlu"] = self._analysis_metadata(slot_analysis)

        next_step_id = self._resolve_next_step(product, step, resolver_message, session)
        selected_api_call = self._selected_api_call(product, step, resolver_message)

        # 시세조회를 트리거하는 옵션(SGI 아파트→KB시세조회 등)을 골랐고, 곧장 결과(api_result)
        # 스텝으로 가는 경우 → 먼저 '전세물건 정보를 입력해주세요' 게이트를 보여주고
        # 입력 후 시세 결과를 낸다. (아파트 선택 → 물건정보 입력 → 시세조회 결과 순서)
        if next_step_id and self._should_gate_price_input(product, selected_api_call, next_step_id):
            self._set_price_input_gate(session, next_step_id, selected_api_call)
            return self._emit_price_input_gate(session)

        if next_step_id:
            self._set_pending_api_call(session, selected_api_call)
            final_step_id, auto_skipped_steps = self._advance_known_steps(product, next_step_id, session)
            session.current_step_id = final_step_id
            payload = self._emit_current_step(
                session,
                analysis,
                decision={
                    "phase": "reply",
                    "previousStepId": step.get("stepId"),
                    "resolverMessage": resolver_message,
                    "matchedNextStepId": next_step_id,
                    "autoSkippedSteps": auto_skipped_steps,
                    "slotStore": session.slots,
                },
            )
            recap_slots = {**nlu_slots, **slot_nlu_slots}
            if recap_slots:
                recap = self._build_slot_recap_prefix(recap_slots)
                if recap:
                    self._prepend_message_prefix(payload, recap, session)
            return payload

        route = self._resolve_product_route(step, resolver_message)
        if route:
            if route.get("routingType") == "integrated":
                missing = [code for code in ("HUG", "SGI", "HF") if not self.kb.product_exists(code)]
                if missing:
                    raise MissingProductFlow(missing[0], f"{missing[0]}_combined.json")
                session.current_step_id = self._next_integrated_step(session.slots)
                if session.current_step_id == INTEGRATED_INELIGIBLE_STEP_ID:
                    session.is_terminal = True
                    return self._emit_integrated_ineligible(
                        session,
                        decision={
                            "phase": "integrated_route_prefilled_ineligible",
                            "previousStepId": step.get("stepId"),
                            "resolverMessage": resolver_message,
                            "slotStore": session.slots,
                        },
                    )
                return self._emit_integrated_virtual_step(
                    session,
                    decision={
                        "phase": "integrated_route",
                        "previousStepId": step.get("stepId"),
                        "resolverMessage": resolver_message,
                        "matchedNextStepId": session.current_step_id,
                        "source": "SystemPrompt.txt + filled slots",
                        "slotStore": session.slots,
                    },
                )
            product_code = route["productCode"].upper()
            target_file = route.get("targetFile")
            if not self.kb.product_exists(product_code):
                raise MissingProductFlow(product_code, target_file)
            session.product_code = product_code
            session.current_step_id = route.get("targetEntryStepId") or "PRODUCT01"
            relation_flow = self._relation_flow_for_entry(product_code, "PRODUCT")
            session.flow_state = {
                "entrySection": "PRODUCT",
                "sectionOrder": (relation_flow or {}).get("sectionOrder") or [],
                "redirectMessage": None,
                "redirectShown": False,
            }
            return self._emit_current_step(
                session,
                analysis,
                decision={
                    "phase": "route",
                    "previousStepId": step.get("stepId"),
                    "resolverMessage": resolver_message,
                    "targetProduct": product_code,
                    "targetFile": target_file,
                    "nextStepId": session.current_step_id,
                    "slotStore": session.slots,
                },
            )

        typo_product = self._typo_product_in_message(message)
        if typo_product and self._is_product_selection_step(step):
            return self._emit_product_typo_confirmation(
                session, step, typo_product, is_overview=self._looks_like_product_overview_request(message)
            )

        return self._repeat_step(session, "선택하신 내용을 정확히 확인하기 어렵습니다. 원하시는 항목을 번호로 선택해주세요.")

    def _advance_known_steps(
        self,
        product: dict[str, Any],
        step_id: str,
        session: ChatSession,
    ) -> tuple[str, list[dict[str, Any]]]:
        skipped: list[dict[str, Any]] = []
        current_step_id = step_id
        visited = set()
        while current_step_id and current_step_id not in visited:
            visited.add(current_step_id)
            step = self._find_step(product, current_step_id)
            # 옵션 라벨로 직접 매핑되거나(슬롯), '네/아니오'로 뭉뚱그린 조건 질문은 추론으로 자동 응답.
            matched_option = self._known_slot_option(step, session.slots) or self._inferred_option(step, session.slots)
            if not matched_option:
                break
            next_step_id = matched_option.get("nextStepId")
            if not next_step_id:
                break
            skipped.append(
                {
                    "stepId": current_step_id,
                    "selectedOptionIndex": matched_option["index"],
                    "selectedOptionLabel": matched_option["label"],
                    "slots": matched_option["slots"],
                    "nextStepId": next_step_id,
                }
            )
            # 시세조회를 트리거하는 주택유형 옵션(아파트→KB시세조회 등)을 자동 선택한 경우
            # → 결과로 바로 가지 않고 '전세물건 정보 입력' 게이트로 보낸다.
            api_call = matched_option.get("apiCall")
            if (
                api_call
                and str(api_call.get("name", "")) in TEST_API_RESULTS
                and (self._find_step(product, next_step_id) or {}).get("type") == "api_result"
            ):
                self._set_price_input_gate(session, next_step_id, api_call)
                return "HOUSING_PRICE_INPUT", skipped
            current_step_id = next_step_id
        return current_step_id, skipped

    # 매칭 시 무시할 서술형 슬롯 (값이 옵션 라벨 등 자유 텍스트라 세션 값과 안 맞을 수 있음)
    _MATCH_IGNORE_SLOTS = {"employment_period"}

    def _known_slot_option(self, step: dict[str, Any], slots: dict[str, Any]) -> dict[str, Any] | None:
        for idx, option in enumerate((step.get("userAction") or {}).get("options") or [], start=1):
            option_slots = self._slots_from_step_answer(step, str(idx))
            match_slots = {k: v for k, v in option_slots.items() if k not in self._MATCH_IGNORE_SLOTS}
            if not match_slots:
                continue
            if all(slots.get(key) == value for key, value in match_slots.items()):
                return {
                    "index": idx,
                    "label": option.get("label", ""),
                    "slots": option_slots,
                    "nextStepId": option.get("nextStepId"),
                    "apiCall": option.get("apiCall"),
                }
        return None

    def _inferred_option(self, step: dict[str, Any], slots: dict[str, Any]) -> dict[str, Any] | None:
        # _known_slot_option이 못 잡는, '네/아니오'로 뭉뚱그린 조건 질문을 이미 채워진 슬롯으로 추론.
        options = (step.get("userAction") or {}).get("options") or []
        if not options:
            return None
        bot_message = str(step.get("botMessage") or "")

        # 재직/소득 충족 여부 (1년 이상 직장인 또는 소득증빙 가능한 개인사업자)
        if ("재직" in bot_message or "직장인" in bot_message) and ("개인사업자" in bot_message or "소득" in bot_message):
            employment_type = slots.get("employment_type")
            satisfied = employment_type == "employee" or (
                employment_type == "business_owner" and slots.get("income_certificate_scraping_available") is True
            )
            first_label = str(options[0].get("label") or "")
            if satisfied and any(token in first_label for token in ("네", "가능", "충족")):
                return {
                    "index": 1,
                    "label": options[0].get("label", ""),
                    "slots": {},
                    "nextStepId": options[0].get("nextStepId"),
                    "apiCall": options[0].get("apiCall"),
                }
        return None
        return None

    def _relation_flow_for_entry(self, product_code: str, entry_section: str) -> dict[str, Any] | None:
        product = self.kb.get_product(product_code)
        relation_flows = product.get("relation", {}).get("relationFlows", [])
        for flow in relation_flows:
            if flow.get("entrySection") == entry_section:
                return flow
        return None

    def _entry_step_id(
        self,
        product_code: str,
        entry_section: str,
        flow: dict[str, Any] | None = None,
    ) -> str:
        product = self.kb.get_product(product_code)
        if flow is None:
            flow = self._relation_flow_for_entry(product_code, entry_section)
        if flow:
            section_order = flow.get("sectionOrder") or ["PRODUCT"]
            return self._first_step_for_section(product, section_order[0])
        return self._first_step_for_section(product, "PRODUCT")

    def _first_step_for_section(self, product: dict[str, Any], section: str) -> str:
        for item in product.get("flow", {}).get("sectionStructure", {}).get("sections", []):
            if item.get("sectionName") == section and item.get("stepIds"):
                return item["stepIds"][0]
        for step in product.get("flow", {}).get("steps", []):
            if step.get("section") == section:
                return step["stepId"]
        steps = product.get("flow", {}).get("steps", [])
        if not steps:
            raise FlowError("Product has no steps")
        return steps[0]["stepId"]

    def _find_step(self, product: dict[str, Any], step_id: str) -> dict[str, Any]:
        for step in product.get("flow", {}).get("steps", []):
            if step.get("stepId") == step_id:
                return step
        raise FlowError(f"Step not found: {step_id}")

    def _resolve_next_step(
        self,
        product: dict[str, Any],
        step: dict[str, Any],
        message: str,
        session: ChatSession | None = None,
    ) -> str | None:
        action = step.get("userAction") or {}
        normalized = message.strip().lower()

        if step.get("nextStepId") and self._is_confirm(action, normalized):
            desired_section = self._desired_next_section(product, step, session)
            if desired_section and self._is_section_exit_step(product, step):
                desired_step_id = self._first_step_for_section(product, desired_section)
                if desired_step_id != step.get("nextStepId"):
                    return desired_step_id
            return step["nextStepId"]

        options = action.get("options") or []
        for idx, option in enumerate(options, start=1):
            label = str(option.get("label", ""))
            if self._matches_option(normalized, label, idx):
                return option.get("nextStepId")

        resolved = self._resolve_relation_next(product, step, normalized) or self._resolve_section_next(product, step, session)
        if resolved:
            return resolved

        # 정보를 자유 텍스트로 입력받는 스텝(선택지 없음)은 사용자가 값을 입력하면
        # 정의된 다음 스텝으로 진행한다. 물건 정보를 입력받는 api 스텝(예: HOUSING01_API)뿐
        # 아니라, MORTGAGE의 아파트명+동/읍/면(APT_PRICE01)·주소검색(ADDRESS01)·인증번호
        # (PHONE_AUTH06) 등 outer type이 question/answer/info이면서 userAction.type이
        # "input"인 자유 텍스트 스텝도 동일하게 처리한다. 이런 스텝은 options 자체가 없으므로
        # 앞의 옵션 매칭 루프로는 절대 next_step_id를 얻을 수 없어, 이 분기가 없으면 항상
        # None을 반환해 "선택하신 내용을 정확히 확인하기 어렵습니다" 응답에 갇히게 된다.
        if (
            step.get("nextStepId")
            and not options
            and normalized
            and (step.get("type") == "api" or action.get("type") == "input")
        ):
            return step["nextStepId"]

        return None

    def _resolve_relation_next(self, product: dict[str, Any], step: dict[str, Any], normalized: str) -> str | None:
        step_id = step.get("stepId")
        for flow in product.get("relation", {}).get("stepRelationFlows", []):
            sources = flow.get("from")
            if isinstance(sources, str):
                source_match = sources == step_id
            else:
                source_match = step_id in (sources or [])
            if not source_match:
                continue

            if flow.get("to"):
                return flow["to"]

            branches = flow.get("branches") or []
            for idx, branch in enumerate(branches, start=1):
                if self._matches_option(normalized, str(branch.get("option", "")), idx):
                    return branch.get("to")

            if step.get("type") in {"answer", "info", "api", "api_result", "confirm"} and branches:
                return branches[0].get("to")
        return None

    def _resolve_section_next(
        self,
        product: dict[str, Any],
        step: dict[str, Any],
        session: ChatSession | None = None,
    ) -> str | None:
        step_id = step.get("stepId")
        desired_section = self._desired_next_section(product, step, session)
        for relation in product.get("relation", {}).get("sectionRelations", []):
            source = relation.get("from") or {}
            target = relation.get("to") or {}
            if source.get("exitStepId") != step_id or not target.get("entryStepId"):
                continue
            if desired_section and target.get("section") != desired_section:
                continue
            return target["entryStepId"]
        if desired_section and self._is_section_exit_step(product, step):
            return self._first_step_for_section(product, desired_section)
        if desired_section:
            return None
        for relation in product.get("relation", {}).get("sectionRelations", []):
            source = relation.get("from") or {}
            target = relation.get("to") or {}
            if source.get("exitStepId") == step_id and target.get("entryStepId"):
                return target["entryStepId"]
        return None

    def _desired_next_section(
        self,
        product: dict[str, Any],
        step: dict[str, Any],
        session: ChatSession | None,
    ) -> str | None:
        if not session or not session.flow_state:
            return None
        order = session.flow_state.get("sectionOrder") or []
        current_section = step.get("section")
        if current_section not in order:
            return None
        try:
            current_index = order.index(current_section)
        except ValueError:
            return None
        for next_section in order[current_index + 1 :]:
            if next_section != current_section:
                return next_section
        return None

    def _is_section_exit_step(self, product: dict[str, Any], step: dict[str, Any]) -> bool:
        step_id = step.get("stepId")
        section = step.get("section")
        for item in product.get("flow", {}).get("sectionStructure", {}).get("sections", []):
            if item.get("sectionName") == section and step_id in (item.get("exitStepIds") or []):
                return True
        return any(
            (relation.get("from") or {}).get("exitStepId") == step_id
            for relation in product.get("relation", {}).get("sectionRelations", [])
        )

    def _resolve_product_route(self, step: dict[str, Any], message: str) -> dict[str, Any] | None:
        action = step.get("userAction") or {}
        normalized = message.strip().lower()
        for idx, option in enumerate(action.get("options") or [], start=1):
            label = str(option.get("label", ""))
            if not self._matches_option(normalized, label, idx):
                continue
            if option.get("routingType") in {"productFlow", "integrated"}:
                return option
        return None

    def _should_gate_price_input(
        self, product: dict[str, Any], selected_api_call: dict[str, Any] | None, next_step_id: str | None
    ) -> bool:
        # 시세/공시가격 조회 apiCall이고, 곧장 결과(api_result) 스텝으로 가는 경우만 게이트를 건다.
        # (HUG는 이미 별도 입력 스텝(HOUSING01_API)이 있어 next가 api_result가 아니라 해당 없음)
        if not selected_api_call or str(selected_api_call.get("name", "")) not in TEST_API_RESULTS:
            return False
        next_step = self._find_step(product, next_step_id) if next_step_id else None
        return (next_step or {}).get("type") == "api_result"

    def _set_price_input_gate(self, session: ChatSession, target_step_id: str, api_call: dict[str, Any]) -> None:
        if session.flow_state is None:
            session.flow_state = {}
        session.flow_state["priceInputTarget"] = target_step_id
        session.flow_state["priceInputApi"] = api_call

    def _emit_price_input_gate(self, session: ChatSession) -> dict[str, Any]:
        # 게이트 대상/apiCall은 flow_state에 미리 세팅돼 있어야 한다.
        target = (session.flow_state or {}).get("priceInputTarget")
        api_call = (session.flow_state or {}).get("priceInputApi")
        session.is_terminal = False
        payload = {
            "sessionId": session.session_id,
            "productCode": session.product_code,
            "stepId": "HOUSING_PRICE_INPUT",
            "section": "HOUSING",
            "type": "api",
            "message": "전세물건 정보를 입력해주세요!",
            "options": [],
            "isTerminal": False,
            "metadata": {
                "productCode": session.product_code,
                "modelProvider": session.model_provider,
                "stepId": "HOUSING_PRICE_INPUT",
                "priceInputTarget": target,
                "apiCall": api_call,
                "trace": [
                    {
                        "stage": "PRICE_INPUT_GATE",
                        "summary": "시세조회 전에 전세물건 정보를 먼저 입력받는다 (주택유형 확인/선택 → 물건정보 입력 → 시세조회 결과)",
                        "data": {"apiCall": api_call, "target": target},
                    }
                ],
            },
        }
        # 사용자가 직전 턴에 명시적으로 트리거한 apiCall(예: '계산이 필요합니다' → 신한은행 간편
        # 계산기)이 pending 상태로 남아 있으면, 시세조회 게이트로 넘어가더라도 그 결과를 먼저
        # 보여준다. (조건 슬롯이 모두 채워져 자동 스킵으로 게이트까지 내달린 경우, 사용자가 고른
        # 계산 결과가 사라지지 않도록 보존)
        pending_api = (session.flow_state or {}).pop("pendingApiCall", None) if session.flow_state else None
        if pending_api:
            self._apply_api_result(payload, pending_api)
        session.history.append(ChatTurn(role="assistant", content=payload["message"], metadata=payload["metadata"]))
        return payload

    def _handle_price_input(self, session: ChatSession, message: str, target_step_id: str) -> dict[str, Any]:
        # 물건정보 입력을 받은 뒤, 보류해 둔 시세조회 apiCall을 결과 스텝에서 적용한다.
        session.history.append(ChatTurn(role="user", content=message))
        self._merge_slots(session, {"property_query": message})
        api_call = session.flow_state.pop("priceInputApi", None)
        session.flow_state.pop("priceInputTarget", None)
        self._set_pending_api_call(session, api_call)
        product = self.kb.get_product(session.product_code)
        final_step_id, auto_skipped_steps = self._advance_known_steps(product, target_step_id, session)
        session.current_step_id = final_step_id
        return self._emit_current_step(
            session,
            decision={
                "phase": "price_input",
                "capturedInput": message,
                "target": target_step_id,
                "autoSkippedSteps": auto_skipped_steps,
                "slotStore": session.slots,
            },
        )

    def _selected_api_call(
        self,
        product: dict[str, Any],
        step: dict[str, Any],
        message: str,
    ) -> dict[str, Any] | None:
        normalized = message.strip().lower()
        action = step.get("userAction") or {}
        for idx, option in enumerate(action.get("options") or [], start=1):
            label = str(option.get("label", ""))
            if self._matches_option(normalized, label, idx) and option.get("apiCall"):
                return {
                    **option["apiCall"],
                    "trigger": "userAction.options",
                    "triggerStepId": step.get("stepId"),
                    "triggerOptionLabel": label,
                }

        step_id = step.get("stepId")
        for flow in product.get("relation", {}).get("stepRelationFlows", []):
            sources = flow.get("from")
            source_match = sources == step_id if isinstance(sources, str) else step_id in (sources or [])
            if not source_match:
                continue
            for idx, branch in enumerate(flow.get("branches") or [], start=1):
                label = str(branch.get("option", ""))
                if self._matches_option(normalized, label, idx) and branch.get("apiCall"):
                    return {
                        **branch["apiCall"],
                        "trigger": "relation.stepRelationFlows.branches",
                        "triggerStepId": step_id,
                        "triggerOptionLabel": label,
                    }
        return None

    def _set_pending_api_call(self, session: ChatSession, api_call: dict[str, Any] | None) -> None:
        if not api_call:
            return
        if session.flow_state is None:
            session.flow_state = {}
        session.flow_state["pendingApiCall"] = api_call

    def _is_confirm(self, action: dict[str, Any], normalized: str) -> bool:
        label = str(action.get("label", ""))
        return (
            action.get("type") == "confirm"
            and (normalized in {"", "1", "1번", "다음", "네", "확인"} or label.lower() in normalized)
        )

    def _matches_option(self, normalized: str, label: str, idx: int) -> bool:
        label_norm = label.strip().lower()
        number_tokens = {str(idx), f"{idx}번", f"{idx} 번"}
        if normalized in number_tokens:
            return True
        if re.fullmatch(r"\d+\s*번?", normalized):
            return False
        if normalized and normalized in label_norm:
            return True
        if label_norm and label_norm in normalized:
            return True
        compact_message = re.sub(r"[^0-9a-z가-힣]+", "", normalized)
        compact_label = re.sub(r"[^0-9a-z가-힣]+", "", label_norm)
        return bool(compact_label and compact_label in compact_message)

    def _single_progress_option(self, step: dict[str, Any]) -> bool:
        action = step.get("userAction") or {}
        if action.get("type") == "confirm":
            return True
        options = action.get("options") or []
        if len(options) != 1:
            return False
        label = str(options[0].get("label") or "").strip()
        return label in {"다음", "확인", "계속"}

    def _emit_current_step(self, session: ChatSession, analysis=None, decision: dict[str, Any] | None = None) -> dict[str, Any]:
        # 자동 스킵 등으로 물건정보 입력 게이트에 도달한 경우 합성 스텝으로 처리한다.
        if session.current_step_id == "HOUSING_PRICE_INPUT":
            return self._emit_price_input_gate(session)
        product = self.kb.get_product(session.product_code)
        step = self._find_step(product, session.current_step_id or "")
        session.is_terminal = self._is_terminal_step(product, step)
        payload = self._step_payload(session, step, analysis, decision)
        api_call = None
        if session.flow_state:
            api_call = session.flow_state.pop("pendingApiCall", None)
        step_api_call = step.get("apiCall")
        if step_api_call and self._defers_api_result(step, step_api_call):
            # 입력을 먼저 받는 api 스텝: 시세/공시가격 조회 결과는 사용자가 물건 정보를
            # 입력한 뒤 다음 api_result 스텝에서 보여준다. (입력 요청과 결과가 동시에
            # 뜨는 모순 방지)
            self._set_pending_api_call(session, step_api_call)
            step_api_call = None
        api_call = api_call or step_api_call
        if api_call:
            self._apply_api_result(payload, api_call)
        redirect_message = session.flow_state.get("redirectMessage") if session.flow_state else None
        if redirect_message and not session.flow_state.get("redirectShown"):
            payload["message"] = f"{redirect_message}\n\n{payload['message']}"
            payload["metadata"]["redirectMessage"] = redirect_message
            session.flow_state["redirectShown"] = True
        # 상담 종료(터미널) 직전, '몰라요'로 임시 진행한 항목을 다시 확인하도록 안내한다.
        if session.is_terminal:
            reminder = self._assumed_items_reminder(session)
            if reminder:
                payload["message"] = f"{payload['message']}\n\n{reminder}"
                payload["metadata"]["assumedItems"] = session.slots.get("__assumed_items__")
        session.history.append(ChatTurn(role="assistant", content=payload["message"], metadata=payload["metadata"]))
        return payload

    def _is_terminal_step(self, product: dict[str, Any], step: dict[str, Any]) -> bool:
        if step.get("type") == "terminal" or step.get("isTerminal") is True:
            return True
        step_id = step.get("stepId")
        terminals = product.get("relation", {}).get("terminalMap", {}).get("terminals", [])
        return any(item.get("stepId") == step_id for item in terminals)

    def _handle_terminal_reply(self, session: ChatSession, message: str) -> dict[str, Any] | None:
        explicit_product = self._explicit_product_switch(message, current_product_code=session.product_code)
        if explicit_product:
            return self._route_to_product_flow(
                session,
                message,
                explicit_product,
                phase="terminal_explicit_product_switch",
                previous_step_id=session.current_step_id,
            )

        if session.current_step_id == INTEGRATED_INELIGIBLE_STEP_ID:
            if self._wants_other_product(message):
                return self._route_terminal_to_integrated_router(session, message)
            return None

        product = self.kb.get_product(session.product_code)
        step = self._find_step(product, session.current_step_id or "")
        if step.get("section") == "APPLY":
            index, label = self._matched_step_option(step, message)
            if index == 1:
                payload = self._emit_synthetic_terminal(
                    session,
                    message,
                    "대출 신청 상담을 진행하겠습니다. 실제 신청 접수와 심사는 제출 서류 및 은행 심사 절차에 따라 진행됩니다.",
                    "apply_now",
                    {"selectedOption": label},
                )
                return self._prepend_terminal_qa_if_present(session, payload, message)
            if index == 2:
                payload = self._emit_synthetic_terminal(
                    session,
                    message,
                    "상담정보를 저장하고 나중에 신청하는 흐름으로 처리하겠습니다. 실제 저장 및 재개 기능은 운영 시스템 연동이 필요합니다.",
                    "save_for_later",
                    {"selectedOption": label},
                )
                return self._prepend_terminal_qa_if_present(session, payload, message)

        terminal_type = step.get("terminalType")
        if terminal_type == "ineligible" and self._wants_other_product(message):
            return self._route_terminal_to_integrated_router(session, message)
        return None

    def _handle_terminal_correction_reply(self, session: ChatSession, message: str) -> dict[str, Any] | None:
        decision = self._last_flow_decision(session)
        if not decision:
            return None
        previous_step_id = decision.get("previousStepId")
        if not previous_step_id or self._is_integrated_virtual_step(str(previous_step_id)):
            return None
        try:
            product = self.kb.get_product(session.product_code)
            previous_step = self._find_step(product, str(previous_step_id))
        except Exception:
            return None

        correction_option = self._correction_option_index(previous_step, message)
        if correction_option is None:
            return None

        current_step_id = session.current_step_id
        session.current_step_id = str(previous_step_id)
        session.is_terminal = False
        self._clear_slots_from_step_options(session, previous_step)
        session.history.append(
            ChatTurn(
                role="user",
                content=message,
                metadata={
                    "terminalCorrection": {
                        "previousStepId": previous_step_id,
                        "correctionOfStepId": current_step_id,
                        "resolvedOptionIndex": correction_option,
                    }
                },
            )
        )

        resolver_message = str(correction_option)
        self._merge_slots(session, self._slots_from_step_answer(previous_step, resolver_message))
        next_step_id = self._resolve_next_step(product, previous_step, resolver_message, session)
        selected_api_call = self._selected_api_call(product, previous_step, resolver_message)
        if not next_step_id:
            return self._repeat_step(
                session,
                "이전 답변을 정정하시는 것으로 이해했습니다. 다시 선택해주세요.",
            )
        self._set_pending_api_call(session, selected_api_call)
        final_step_id, auto_skipped_steps = self._advance_known_steps(product, next_step_id, session)
        session.current_step_id = final_step_id
        return self._emit_current_step(
            session,
            decision={
                "phase": "terminal_correction_reply",
                "previousStepId": previous_step.get("stepId"),
                "correctionOfStepId": current_step_id,
                "resolverMessage": resolver_message,
                "matchedNextStepId": next_step_id,
                "autoSkippedSteps": auto_skipped_steps,
                "slotStore": session.slots,
            },
        )

    def _repeat_terminal_step(self, session: ChatSession, message: str, prefix: str) -> dict[str, Any]:
        session.history.append(
            ChatTurn(
                role="user",
                content=message,
                metadata={
                    "terminalFallback": {
                        "stepId": session.current_step_id,
                        "reason": "unmatched_terminal_reply",
                    }
                },
            )
        )
        payload = self._repeat_step(session, prefix)
        payload["metadata"]["trace"].insert(
            0,
            {
                "stage": "TERMINAL_FALLBACK",
                "summary": "terminal 단계에서 선택지와 매칭되지 않은 입력을 새 상담 시작으로 처리하지 않고 현재 step을 유지",
                "data": {
                    "productCode": session.product_code,
                    "stepId": session.current_step_id,
                    "userMessage": message,
                    "action": "repeat_current_step",
                },
            },
        )
        return payload

    def _handle_correction_reply(self, session: ChatSession, message: str) -> dict[str, Any] | None:
        if not self._looks_like_correction(message):
            return None
        decision = self._last_flow_decision(session)
        if not decision:
            return None
        previous_step_id = decision.get("previousStepId")
        if not previous_step_id:
            return None
        if self._is_integrated_virtual_step(str(previous_step_id)):
            return None

        product = self.kb.get_product(session.product_code)
        previous_step = self._find_step(product, str(previous_step_id))
        if self._looks_like_qa_question(message) and not self._has_selection_commit(message):
            return None
        correction_option = self._correction_option_index(previous_step, message)
        current_step_id = session.current_step_id
        if correction_option is None:
            return None

        session.current_step_id = str(previous_step_id)
        session.is_terminal = False
        self._clear_slots_from_step_options(session, previous_step)
        session.history.append(
            ChatTurn(
                role="user",
                content=message,
                metadata={
                    "correction": {
                        "previousStepId": previous_step_id,
                        "correctionOfStepId": current_step_id,
                        "resolvedOptionIndex": correction_option,
                    }
                },
            )
        )

        resolver_message = str(correction_option)
        self._merge_slots(session, self._slots_from_step_answer(previous_step, resolver_message))
        next_step_id = self._resolve_next_step(product, previous_step, resolver_message, session)
        selected_api_call = self._selected_api_call(product, previous_step, resolver_message)
        if not next_step_id:
            return self._repeat_step(
                session,
                "이전 답변을 정정하시는 것으로 이해했습니다. 다시 선택해주세요.",
            )

        self._set_pending_api_call(session, selected_api_call)
        final_step_id, auto_skipped_steps = self._advance_known_steps(product, next_step_id, session)
        session.current_step_id = final_step_id
        return self._emit_current_step(
            session,
            decision={
                "phase": "correction_reply",
                "previousStepId": previous_step.get("stepId"),
                "correctionOfStepId": current_step_id,
                "resolverMessage": resolver_message,
                "matchedNextStepId": next_step_id,
                "autoSkippedSteps": auto_skipped_steps,
                "slotStore": session.slots,
            },
        )

    def _looks_like_correction(self, message: str) -> bool:
        normalized = message.strip().lower()
        if not normalized:
            return False
        correction_tokens = (
            "잘못",
            "정정",
            "번복",
            "다시 답",
            "다시 선택",
            "바꿀",
            "바꿔",
            "실수",
            "아니야",
            "아냐",
            "아닌거",
            "아닌 것",
        )
        return any(token in normalized for token in correction_tokens)

    def _last_flow_decision(self, session: ChatSession) -> dict[str, Any] | None:
        current_step_id = session.current_step_id
        fallback: dict[str, Any] | None = None
        for turn in reversed(session.history):
            if turn.role != "assistant":
                continue
            for event in turn.metadata.get("trace") or []:
                if event.get("stage") != "FLOW_DECISION":
                    continue
                data = dict(event.get("data") or {})
                if not data.get("previousStepId"):
                    continue
                if fallback is None:
                    fallback = data
                matched = data.get("matchedNextStepId") or data.get("nextStepId")
                if current_step_id and matched == current_step_id:
                    return data
        return fallback

    def _correction_option_index(self, step: dict[str, Any], message: str) -> int | None:
        option_index, _ = self._matched_step_option(step, message)
        if option_index:
            return option_index

        normalized = message.strip().lower()
        action = step.get("userAction") or {}
        options = action.get("options") or []
        if "규제" in normalized:
            means_not_currently_regulated = any(
                token in normalized
                for token in ("아닌", "아니", "해제", "풀렸", "비규제")
            )
            means_currently_regulated = any(
                token in normalized
                for token in ("현재도", "맞", "규제지역이야", "규제지역이에요")
            ) and not means_not_currently_regulated
            for idx, option in enumerate(options, start=1):
                label = str(option.get("label") or "")
                if means_not_currently_regulated and (
                    "규제지역이 아니" in label or "규제 대상 지역이 아니" in label
                ):
                    return idx
                if means_currently_regulated and "현재도 규제" in label:
                    return idx

        scored: list[tuple[int, int]] = []
        message_tokens = self._qa_tokens(normalized)
        for idx, option in enumerate(options, start=1):
            label = str(option.get("label") or "")
            label_tokens = self._qa_tokens(label)
            overlap = message_tokens & label_tokens
            if len(overlap) >= 3:
                scored.append((len(overlap), idx))
        if scored:
            scored.sort(reverse=True)
            return scored[0][1]

        return None

    def _clear_slots_from_step_options(self, session: ChatSession, step: dict[str, Any]) -> None:
        action = step.get("userAction") or {}
        for idx, _option in enumerate(action.get("options") or [], start=1):
            for key in self._slots_from_step_answer(step, str(idx)):
                session.slots.pop(key, None)

    def _wants_other_product(self, message: str) -> bool:
        normalized = message.strip().lower()
        return any(token in normalized for token in ("다른", "추천", "안내", "네", "응", "좋아", "1"))

    def _has_selection_commit(self, message: str) -> bool:
        normalized = message.strip().lower()
        return any(
            token in normalized
            for token in (
                "진행",
                "신청",
                "선택",
                "하겠습니다",
                "할래",
                "볼게",
                "바꿔",
                "변경",
                "전환",
            )
        )

    def _prepend_terminal_qa_if_present(
        self,
        session: ChatSession,
        payload: dict[str, Any],
        message: str,
    ) -> dict[str, Any]:
        if not self._looks_like_qa_question(message):
            return payload
        qa_answer = self._qa_answer_for_message(session, self._terminal_qa_query(message))
        if not qa_answer:
            return payload

        payload["message"] = f"{qa_answer['message']}\n\n{payload['message']}"
        payload["metadata"]["qa"] = qa_answer["metadata"]
        for event in reversed(qa_answer["metadata"].get("traceEvents", [])):
            payload["metadata"]["trace"].insert(0, event)
        payload["metadata"]["trace"].insert(
            0,
            {
                "stage": "TERMINAL_QA_INTERLUDE",
                "summary": "APPLY terminal 선택과 함께 들어온 Q&A를 먼저 답변한 뒤 terminal action을 유지",
                "data": qa_answer["metadata"],
            },
        )
        if session.history and session.history[-1].role == "assistant":
            session.history[-1].content = payload["message"]
            session.history[-1].metadata = payload["metadata"]
        return payload

    def _terminal_qa_query(self, message: str) -> str:
        if "?" in message:
            return message.split("?", 1)[0] + "?"
        normalized = message.strip()
        for token in ("바로 상담", "상담 신청", "신청하기", "진행할게", "진행하겠습니다"):
            index = normalized.find(token)
            if index > 0:
                return normalized[:index].strip()
        return message

    def _route_terminal_to_integrated_router(self, session: ChatSession, message: str) -> dict[str, Any]:
        previous_step_id = session.current_step_id
        session.history.append(
            ChatTurn(
                role="user",
                content=message,
                metadata={"syntheticPolicy": {"type": "terminal_other_product_route"}},
            )
        )
        session.product_code = "INTEGRATED"
        # PRODUCT02는 "상품 추천 요청을 통합 플로우로 직접 라우팅" 리팩터링으로 제거되어
        # INTEGRATED_combined.json에 더 이상 존재하지 않는다. 상품 선택 메뉴는 이제 PRODUCT01
        # 하나로 병합되었으므로 그쪽으로 되돌린다.
        session.current_step_id = "PRODUCT01"
        session.is_terminal = False
        relation_flow = self._relation_flow_for_entry("INTEGRATED", "PRODUCT")
        session.flow_state = {
            "entrySection": "PRODUCT",
            "sectionOrder": (relation_flow or {}).get("sectionOrder") or [],
            "redirectMessage": None,
            "redirectShown": False,
        }
        return self._emit_current_step(
            session,
            decision={
                "phase": "terminal_other_product_route",
                "previousTerminalStepId": previous_step_id,
                "source": "terminal botMessage 다른 전세대출 안내 문구",
                "syntheticPolicy": "route_to_integrated_product_router",
                "slotStore": session.slots,
            },
        )

    def _route_to_product_flow(
        self,
        session: ChatSession,
        message: str,
        product_code: str,
        *,
        phase: str,
        previous_step_id: str | None,
    ) -> dict[str, Any]:
        product_code = product_code.upper()
        if not self.kb.product_exists(product_code):
            return None
        session.history.append(
            ChatTurn(
                role="user",
                content=message,
                metadata={
                    "syntheticPolicy": {
                        "type": "explicit_product_switch",
                        "targetProduct": product_code,
                    }
                },
            )
        )
        session.product_code = product_code
        session.current_step_id = "PRODUCT01"
        session.is_terminal = False
        relation_flow = self._relation_flow_for_entry(product_code, "PRODUCT")
        session.flow_state = {
            "entrySection": "PRODUCT",
            "sectionOrder": (relation_flow or {}).get("sectionOrder") or [],
            "redirectMessage": None,
            "redirectShown": False,
        }
        return self._emit_current_step(
            session,
            decision={
                "phase": phase,
                "previousStepId": previous_step_id,
                "targetProduct": product_code,
                "nextStepId": session.current_step_id,
                "source": "explicit product-switch intent",
                "slotStore": session.slots,
            },
        )

    # 상품 코드/명칭 오타 감지용 별칭
    _PRODUCT_ALIASES = {
        "SGI": ("sgi", "서울보증보험", "서울보증"),
        "HUG": ("hug", "주택도시보증공사", "주택도시보증"),
        "HF": ("hf", "주택금융공사", "주택금융", "주금공"),
    }
    _PRODUCT_DISPLAY = {
        "SGI": "서울보증보험(SGI)",
        "HUG": "주택도시보증공사(HUG)",
        "HF": "주택금융공사(HF)",
    }
    # 한글 음차·약칭 (유사도로는 못 잡는 짧은 표기라 부분일치로 우선 처리)
    _PRODUCT_PHONETIC = {
        "HUG": ("허그",),
        "SGI": ("에스지아이", "에스쥐아이"),
        "HF": ("에이치에프",),
    }

    def _typo_product_in_message(self, message: str) -> str | None:
        # 정확히 인식되는 경우는 오타가 아니므로 제외한다.
        if self._explicit_product_in_message(message):
            return None
        text = message.lower()
        # 한글 음차·약칭은 유사도로 못 잡으므로 부분일치로 우선 확인한다.
        for product, phonetics in self._PRODUCT_PHONETIC.items():
            if any(phonetic in text for phonetic in phonetics):
                return product
        best_product, best_ratio = None, 0.0
        for token in re.findall(r"[0-9a-z가-힣]+", message.lower()):
            token_ascii = token.isascii()
            # 영문 코드 유사어(HG, SIG 등)는 2글자부터, 한글 별칭은 3글자부터 비교한다.
            if token_ascii:
                if not (2 <= len(token) <= 6 and token.isalpha()):
                    continue
            elif len(token) < 3:
                continue
            for product, aliases in self._PRODUCT_ALIASES.items():
                for alias in aliases:
                    if alias.isascii() != token_ascii:  # 같은 문자 체계끼리만 비교
                        continue
                    ratio = difflib.SequenceMatcher(None, token, alias).ratio()
                    if ratio > best_ratio:
                        best_ratio, best_product = ratio, product
        return best_product if best_ratio >= 0.6 else None

    def _is_product_selection_step(self, step: dict[str, Any] | None) -> bool:
        action = (step or {}).get("userAction") or {}
        if action.get("type") != "select":
            return False
        return any(opt.get("routingType") or opt.get("productCode") for opt in action.get("options") or [])

    def _current_step_is_product_selection(self, session: ChatSession) -> bool:
        if self._is_integrated_virtual_step(session.current_step_id):
            return False
        product = self.kb.get_product(session.product_code)
        step = self._find_step(product, session.current_step_id or "") if product else None
        return self._is_product_selection_step(step)

    def _emit_product_typo_confirmation(
        self, session: ChatSession, step: dict[str, Any], product_code: str, is_overview: bool = False
    ) -> dict[str, Any]:
        if session.flow_state is None:
            session.flow_state = {}
        session.flow_state["pendingProductConfirm"] = product_code
        # 원래 요청이 '설명'이었으면, 확인 후 상담으로 직행하지 않고 설명 → 상담 여부 확인으로 간다.
        session.flow_state["pendingProductConfirmOverview"] = is_overview
        display = self._PRODUCT_DISPLAY.get(product_code, product_code)
        message = f"혹시 {display} 상품을 말씀하신 걸까요?"
        options = [{"label": "네, 맞아요"}, {"label": "아니요, 다시 선택할게요"}]
        payload = {
            "sessionId": session.session_id,
            "productCode": session.product_code,
            "stepId": "PRODUCT_TYPO_CONFIRM",
            "section": step.get("section") or "PRODUCT",
            "type": "question",
            "message": message,
            "options": options,
            "isTerminal": False,
            "metadata": {
                "productCode": session.product_code,
                "modelProvider": session.model_provider,
                "stepId": "PRODUCT_TYPO_CONFIRM",
                "pendingProductConfirm": product_code,
                "trace": [
                    {
                        "stage": "PRODUCT_TYPO_CONFIRM",
                        "summary": "상품명 오타/유사어로 추정되어 어떤 상품인지 확인을 요청",
                        "data": {"detectedProduct": product_code, "userMessage": message},
                    }
                ],
            },
        }
        session.history.append(ChatTurn(role="assistant", content=payload["message"], metadata=payload["metadata"]))
        return payload

    def _emit_product_reselect_menu(self, session: ChatSession, message: str, prefix: str | None = None) -> dict[str, Any]:
        # 상품 오타 확인을 거절했을 때 등, 사용자가 상품을 다시 고를 수 있도록 상품 선택 메뉴를 띄운다.
        # 슬롯은 유지하므로 다른 상품을 골라도 이미 답한 조건은 다시 묻지 않는다.
        session.history.append(
            ChatTurn(role="user", content=message, metadata={"syntheticPolicy": {"type": "product_reselect"}})
        )
        session.product_code = "INTEGRATED"
        session.current_step_id = INTEGRATED_PRODUCT_SELECT_STEP_ID
        session.is_terminal = False
        relation_flow = self._relation_flow_for_entry("INTEGRATED", "PRODUCT")
        session.flow_state = {
            "entrySection": "PRODUCT",
            "sectionOrder": (relation_flow or {}).get("sectionOrder") or [],
            "redirectMessage": None,
            "redirectShown": False,
        }
        return self._emit_integrated_virtual_step(
            session,
            decision={
                "phase": "product_reselect",
                "source": "product typo confirmation declined",
                "slotStore": session.slots,
            },
            prefix=prefix,
        )

    def _handle_product_typo_confirmation(
        self, session: ChatSession, message: str, product_code: str
    ) -> dict[str, Any] | None:
        normalized = message.strip().lower()
        yes = normalized in {"1", "o", "ㅇ", "yes"} or any(
            token in normalized for token in ("네", "예", "맞아", "맞아요", "맞습니다", "응", "그래", "확인", "좋아")
        )
        no = normalized in {"2", "x"} or any(
            token in normalized for token in ("아니", "아뇨", "아녀", "틀", "no")
        )
        if yes:
            session.flow_state.pop("pendingProductConfirm", None)
            is_overview = session.flow_state.pop("pendingProductConfirmOverview", False)
            if is_overview:
                # 원래 '설명' 요청이었으면 해당 상품만 설명하고 상담 진행 여부를 묻는다.
                session.history.append(ChatTurn(role="user", content=message))
                return self._emit_product_overview_start_confirm(session, product_code)
            return self._route_to_product_flow(
                session,
                message,
                product_code,
                phase="product_typo_confirmed",
                previous_step_id=session.current_step_id,
            )
        if no:
            session.flow_state.pop("pendingProductConfirm", None)
            session.flow_state.pop("pendingProductConfirmOverview", None)
            # 현재 스텝을 반복(=진행처럼 보임)하지 않고, 상품 선택 메뉴(HUG/SGI/HF)를 보여준다.
            return self._emit_product_reselect_menu(
                session, message, "알겠습니다. 원하시는 상품을 선택해주세요."
            )
        # 확인/부정 어느 쪽도 아니면 확인 상태를 해제하고 일반 처리로 넘긴다.
        session.flow_state.pop("pendingProductConfirm", None)
        session.flow_state.pop("pendingProductConfirmOverview", None)
        return None

    def _emit_product_overview_start_confirm(self, session: ChatSession, product_code: str) -> dict[str, Any]:
        # 요청한 상품만 설명하고 '이 상품으로 상담할까요?'를 묻는다.
        if session.flow_state is None:
            session.flow_state = {}
        session.flow_state["pendingProductStartConfirm"] = product_code
        display = self._PRODUCT_DISPLAY.get(product_code, product_code)
        card = self._product_card_table(product_code)
        message = (
            f"**{display} 상품 안내**\n\n{card}\n\n이 상품으로 상담을 진행해드릴까요?"
        )
        options = [{"label": "네, 진행할게요"}, {"label": "아니요, 다른 상품 볼게요"}]
        payload = {
            "sessionId": session.session_id,
            "productCode": session.product_code,
            "stepId": "PRODUCT_START_CONFIRM",
            "section": "PRODUCT",
            "type": "question",
            "message": message,
            "options": options,
            "isTerminal": False,
            "metadata": {
                "productCode": session.product_code,
                "modelProvider": session.model_provider,
                "stepId": "PRODUCT_START_CONFIRM",
                "pendingProductStartConfirm": product_code,
                "trace": [
                    {
                        "stage": "PRODUCT_OVERVIEW",
                        "summary": "요청한 상품만 설명하고 상담 진행 여부를 확인",
                        "data": {"targetProduct": product_code},
                    }
                ],
            },
        }
        session.history.append(ChatTurn(role="assistant", content=payload["message"], metadata=payload["metadata"]))
        return payload

    def _handle_product_start_confirm(
        self, session: ChatSession, message: str, product_code: str
    ) -> dict[str, Any] | None:
        normalized = message.strip().lower()
        yes = normalized in {"1", "o", "ㅇ", "yes"} or any(
            token in normalized for token in ("네", "예", "진행", "맞아", "응", "그래", "좋아", "할게")
        )
        no = normalized in {"2", "x"} or any(token in normalized for token in ("아니", "아뇨", "다른", "no"))
        if yes:
            session.flow_state.pop("pendingProductStartConfirm", None)
            return self._route_to_product_flow(
                session, message, product_code, phase="product_start_confirmed", previous_step_id=session.current_step_id
            )
        if no:
            session.flow_state.pop("pendingProductStartConfirm", None)
            session.history.append(ChatTurn(role="user", content=message))
            return self._emit_start_product_overview(session, message, None)
        session.flow_state.pop("pendingProductStartConfirm", None)
        return None

    # '몰라요' 대응용 용어 설명 (스텝 문구에 포함된 키워드로 매칭)
    _DONT_KNOW_GLOSSARY = (
        (("공동임차인",), "공동임차인은 한 채의 집을 두 명 이상이 함께 임차(계약)하는 경우예요. 배우자·가족과 공동 명의로 계약했다면 '공동임차인', 혼자 계약했다면 '아닙니다'에 해당해요."),
        (("금융비용부담률",), "금융비용부담률은 소득 대비 대출이자 등 금융비용의 비율이에요. 보통 연소득의 40%를 넘지 않아야 이용이 수월합니다."),
        (("규제지역", "투기"), "규제지역은 투기지역·투기과열지구를 말해요. 보유 주택이 이런 지역의 3억원 초과 주택이면 제한될 수 있어요."),
        (("수분양자",), "최초 수분양자는 신축 주택을 분양받은 첫 번째 사람(원분양자)을 말해요."),
        (("무주택", "1주택", "주택보유", "주택 보유"), "부부 합산 보유 주택 수예요. 보유 주택이 없으면 무주택, 한 채면 1주택, 두 채 이상이면 2주택입니다."),
        (("임대차계약", "보증금"), "임대차계약을 체결하고 임차보증금의 5% 이상을 이미 지급했는지를 확인하는 항목이에요."),
        (("재직", "소득금액증명원", "개인사업자"), "직장인은 재직기간(보통 1년 이상), 개인사업자는 소득금액증명원 스크래핑 가능 여부로 소득을 확인해요."),
        (("아파트", "연립", "다세대", "주택 유형"), "전세 물건의 주택 유형이에요. 아파트, 연립·다세대, 그 외 기타 주택 중에서 고르시면 돼요."),
        (("신규계약", "갱신"), "이번에 처음 맺은 계약이면 신규계약, 기존 계약을 연장한 거면 갱신계약이에요."),
    )

    def _looks_like_dont_know(self, message: str) -> bool:
        text = message.strip().lower().replace(" ", "")
        if not text:
            return False
        return any(token in text for token in ("몰라", "모르겠", "모름", "글쎄", "잘모"))

    def _glossary_for_step(self, step: dict[str, Any]) -> str:
        haystack = str(step.get("botMessage") or "")
        for option in (step.get("userAction") or {}).get("options") or []:
            haystack += " " + str(option.get("label") or "")
        for keywords, explanation in self._DONT_KNOW_GLOSSARY:
            if any(keyword in haystack for keyword in keywords):
                return explanation
        return ""

    def _current_step_for_help(self, session: ChatSession) -> dict[str, Any] | None:
        if self._is_integrated_virtual_step(session.current_step_id):
            return self._integrated_step_for_nlu(session.current_step_id)
        product = self.kb.get_product(session.product_code)
        return self._find_step(product, session.current_step_id or "")

    def _handle_dont_know(self, session: ChatSession, message: str) -> dict[str, Any] | None:
        if not self._looks_like_dont_know(message) or session.is_terminal or not session.current_step_id:
            return None
        is_virtual = self._is_integrated_virtual_step(session.current_step_id)
        step = self._current_step_for_help(session)
        if not step:
            return None
        action = step.get("userAction") or {}
        if action.get("type") == "confirm":
            options = [{"label": action.get("label", "다음")}]
        else:
            options = action.get("options") or []
        if not options:
            return None

        explanation = self._glossary_for_step(step)
        fs = session.flow_state if session.flow_state is not None else {}
        session.flow_state = fs
        already_explained = fs.get("dontKnowStepId") == session.current_step_id
        session.history.append(ChatTurn(role="user", content=message))

        if not already_explained:
            fs["dontKnowStepId"] = session.current_step_id
            tail = "\n\n위 설명을 참고해 선택해 주세요. 그래도 판단이 어려우시면 한 번 더 '몰라요'라고 답해 주시면 일단 진행해 드릴게요."
            prefix = (explanation + tail) if explanation else ("이 항목이 헷갈리시면 아래 선택지를 참고해 주세요." + tail)
            if is_virtual:
                return self._emit_integrated_virtual_step(
                    session, decision={"phase": "dont_know_explain", "slotStore": session.slots}, prefix=prefix
                )
            return self._repeat_step(session, prefix)

        # 2차 '몰라요': 안전하게 진행 (첫 선택지로 가정하고 확인 필요 표시)
        fs.pop("dontKnowStepId", None)
        return self._advance_with_default(session, is_virtual, step, options)

    def _advance_with_default(
        self, session: ChatSession, is_virtual: bool, step: dict[str, Any], options: list[dict[str, Any]]
    ) -> dict[str, Any]:
        default_label = str(options[0].get("label") or "1")
        warn = f"⚠️ 확인이 안 된 항목이라 일단 '{default_label}'(으)로 가정하고 진행합니다. 실제 신청 전 반드시 확인이 필요합니다."
        # 임시 진행한 항목을 기록해 두었다가 상담 종료 직전에 다시 확인하도록 안내한다.
        assumed = session.slots.setdefault("__assumed_items__", [])
        assumed.append({"topic": self._assumed_topic(step), "assumed": default_label})
        if is_virtual:
            step_id = session.current_step_id or ""
            self._merge_slots(session, self._slots_from_integrated_answer(step_id, 1))
            session.current_step_id = self._next_integrated_step(session.slots)
            if session.current_step_id == INTEGRATED_INELIGIBLE_STEP_ID:
                session.is_terminal = True
                return self._emit_integrated_ineligible(
                    session, decision={"phase": "dont_know_default", "slotStore": session.slots}
                )
            return self._emit_integrated_virtual_step(
                session, decision={"phase": "dont_know_default", "slotStore": session.slots}, prefix=warn
            )
        product = self.kb.get_product(session.product_code)
        next_step_id = self._resolve_next_step(product, step, default_label, session)
        if not next_step_id:
            return self._repeat_step(session, warn)
        self._merge_slots(session, self._slots_from_step_answer(step, default_label))
        self._set_pending_api_call(session, self._selected_api_call(product, step, default_label))
        final_step_id, _ = self._advance_known_steps(product, next_step_id, session)
        session.current_step_id = final_step_id
        payload = self._emit_current_step(session, decision={"phase": "dont_know_default", "slotStore": session.slots})
        return self._prepend_message_prefix(payload, warn, session)

    _ASSUMED_TOPIC_MAP = (
        ("공동임차인", "공동임차인 여부"),
        ("금융비용부담률", "금융비용부담률(40% 이내) 여부"),
        ("규제지역", "규제지역 해당 여부"),
        ("수분양자", "임대인/임차인 자격 조건"),
        ("무주택", "주택 보유 수"),
        ("임대차계약", "임대차계약 및 보증금 지급 여부"),
        ("재직", "재직·소득 조건"),
        ("아파트", "주택 유형"),
        ("신규계약", "계약 형태(신규/갱신)"),
    )

    def _assumed_topic(self, step: dict[str, Any]) -> str:
        haystack = str(step.get("botMessage") or "")
        for option in (step.get("userAction") or {}).get("options") or []:
            haystack += " " + str(option.get("label") or "")
        for keyword, topic in self._ASSUMED_TOPIC_MAP:
            if keyword in haystack:
                return topic
        return "확인 항목"

    def _assumed_items_reminder(self, session: ChatSession) -> str:
        items = session.slots.get("__assumed_items__") or []
        if not items:
            return ""
        lines = ["⚠️ 상담 중 '몰라요'로 임시 진행한 항목이 있어요. 실제 신청 전 아래 내용을 꼭 다시 확인해 주세요:"]
        for item in items:
            topic = item.get("topic") or "확인 항목"
            assumed = item.get("assumed") or ""
            lines.append(f"  • {topic} — 임시로 '{assumed}'(으)로 진행")
        return "\n".join(lines)

    # 상품 전환 의도로 보는 표현
    _PRODUCT_SWITCH_TOKENS = (
        "상품으로",
        "상담",
        "진행",
        "신청",
        "선택",
        "바꿔",
        "바꿀게",
        "바꿀래",
        "변경",
        "전환",
        "볼게",
        "보겠습니다",
        "보고 싶",
    )

    def _has_product_switch_intent(self, normalized: str) -> bool:
        return any(token in normalized for token in self._PRODUCT_SWITCH_TOKENS)

    def _explicit_product_switch(self, message: str, *, current_product_code: str) -> str | None:
        product_code = infer_product_code(message)
        if product_code not in {"HUG", "SGI", "HF"} or product_code == current_product_code:
            return None
        if self._has_product_switch_intent(message.strip().lower()):
            return product_code
        return None

    def _typo_product_switch_in_message(self, message: str, *, current_product_code: str) -> str | None:
        # 오타/유사표기로 다른 상품 전환을 요청한 경우(예: "HUF로 다시 진행할래" → HF)를 감지한다.
        product_code = self._typo_product_in_message(message)
        if product_code not in {"HUG", "SGI", "HF"} or product_code == current_product_code:
            return None
        if self._has_product_switch_intent(message.strip().lower()):
            return product_code
        return None

    # 상품 자료에 정의되지 않은 정보는 정해진 슬롯(직장인/사업자, 아파트/연립 등) 어디에도
    # 깔끔히 매핑되지 않는다. 억지 매핑 대신 범주별로 '확정 불가 안내 + 상담원 연결'로 핸드오프한다.
    # (주택 유형은 원본 플로우에 '기타 주택' 선택지가 있어 제외)
    _OUT_OF_SCOPE_CATEGORIES = (
        {
            "category": "employment",
            "label": "재직·소득 요건",
            "keywords": ("육아휴직", "무급휴직", "출산휴가", "병가", "산재", "휴직", "정직", "대기발령", "프리랜서", "일용직"),
            "detail": "재직 유지 여부와 소득 증빙(재직증명서·소득금액증명원 등) 가능 여부",
        },
        {
            "category": "credit",
            "label": "신용·채무 상황",
            "keywords": ("신용불량", "개인회생", "개인파산", "파산", "채무조정", "연체", "압류이력"),
            "detail": "신용·보증 심사 결과",
        },
        {
            "category": "applicant",
            "label": "신청 대상 자격",
            "keywords": ("외국인", "재외국민", "영주권", "법인", "미성년"),
            "detail": "신청 대상 자격 요건",
        },
    )
    _OUT_OF_SCOPE_NEGATIONS = ("없", "아니", "아님", "제외", "않", "안하", "안해", "안했", "안돼", "면제")

    def _out_of_scope_category(self, message: str) -> tuple[dict[str, Any], str] | tuple[None, None]:
        text = str(message).replace(" ", "")
        for category in self._OUT_OF_SCOPE_CATEGORIES:
            for keyword in category["keywords"]:
                idx = text.find(keyword)
                if idx == -1:
                    continue
                # "연체 없어요"처럼 바로 뒤에 부정 표현이 오면 자료 밖 상황이 아니므로 건너뛴다.
                after = text[idx + len(keyword): idx + len(keyword) + 5]
                if any(neg in after for neg in self._OUT_OF_SCOPE_NEGATIONS):
                    continue
                return category, keyword
        return None, None

    def _emit_out_of_scope_handoff(
        self, session: ChatSession, message: str, category: dict[str, Any], matched: str
    ) -> dict[str, Any]:
        # 자료 범위 밖 정보 → 확정 불가 안내 + 영업점/상담원 연결 (억지 매핑 금지).
        if not session.product_code:
            session.product_code = "INTEGRATED"
        session.is_terminal = True
        response = (
            f"말씀하신 '{matched}' 관련 {category['label']}은 원본 상담 자료로는 충족 여부를 확정하기 어렵습니다.\n\n"
            f"{category['detail']}에 따라 판단이 달라질 수 있어 비대면으로는 진행이 어렵습니다. "
            "자세한 신청 가능 여부는 영업점 또는 상담원을 통해 확인해 주세요."
        )
        return self._emit_synthetic_terminal(
            session,
            message,
            response,
            policy_type="out_of_scope_handoff",
            details={"category": category["category"], "matched": matched},
        )

    def _emit_synthetic_terminal(
        self,
        session: ChatSession,
        user_message: str,
        response_message: str,
        policy_type: str,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        session.history.append(
            ChatTurn(
                role="user",
                content=user_message,
                metadata={"syntheticPolicy": {"type": policy_type, "details": details or {}}},
            )
        )
        payload = {
            "sessionId": session.session_id,
            "productCode": session.product_code,
            "stepId": session.current_step_id,
            "section": "APPLY",
            "type": "terminal",
            "message": response_message,
            "options": [],
            "isTerminal": True,
            "metadata": {
                "productCode": session.product_code,
                "modelProvider": session.model_provider,
                "answerSource": "synthetic-policy:terminal-action",
                "answerError": None,
                "stepId": session.current_step_id,
                "section": "APPLY",
                "type": "terminal",
                "slots": session.slots,
                "syntheticPolicy": {
                    "type": policy_type,
                    "reason": "APPLY step has terminal choices without nextStepId in original JSON",
                    "details": details or {},
                },
                "trace": [
                    {
                        "stage": "TERMINAL_ACTION",
                        "summary": "원본 APPLY terminal 선택지에 nextStepId가 없어 엔진 정책으로 종료 응답 처리",
                        "data": {"policyType": policy_type, "details": details or {}},
                    },
                    {
                        "stage": "FINAL_ANSWER",
                        "summary": "화면에 출력할 최종 상담 메시지",
                        "data": {
                            "sessionId": session.session_id,
                            "modelProvider": session.model_provider,
                            "productCode": session.product_code,
                            "stepId": session.current_step_id,
                            "section": "APPLY",
                            "type": "terminal",
                            "message": response_message,
                            "options": [],
                            "isTerminal": True,
                        },
                    },
                ],
            },
        }
        session.history.append(ChatTurn(role="assistant", content=payload["message"], metadata=payload["metadata"]))
        return payload

    def _repeat_step(self, session: ChatSession, prefix: str) -> dict[str, Any]:
        product = self.kb.get_product(session.product_code)
        step = self._find_step(product, session.current_step_id or "")
        payload = self._step_payload(session, step)
        payload["message"] = f"{prefix}\n\n{payload['message']}"
        session.history.append(ChatTurn(role="assistant", content=payload["message"], metadata=payload["metadata"]))
        return payload

    def _try_answer_qa(self, session: ChatSession, message: str) -> dict[str, Any] | None:
        if self._looks_like_current_option(session, message) and not self._looks_like_qa_question(message):
            return None
        if not self._looks_like_qa_question(message):
            return None
        qa_answer = self._qa_answer_for_message(session, message)
        if not qa_answer:
            return None

        matched = qa_answer["metadata"].get("matchedQuestion") or {}

        session.history.append(
            ChatTurn(
                role="user",
                content=message,
                metadata={
                    "qa": {
                        "matchedId": matched.get("id"),
                        "score": matched.get("score"),
                        "stage1Score": matched.get("stage1Score"),
                        "product": matched.get("product"),
                        "category": matched.get("category"),
                        "intent": matched.get("intent"),
                    }
                },
            )
        )
        current_payload = self._current_step_payload_without_history(session)
        payload = current_payload
        echo_text = message if len(message) <= 48 else message[:45] + "..."
        question_echo = f'"{echo_text}"에 대해 확인해드릴게요.\n\n'
        matched_category = matched.get("category")
        is_overview = matched_category == "상품개요"
        if is_overview and self._current_step_is_product_selection(session):
            # 상품 선택 단계에서의 개요/비교 답변: 동일한 상품 메뉴를 다시 붙이지 않고
            # 선택 안내만 덧붙여 중복을 없앤다. (선택 버튼은 payload["options"]로 유지)
            payload["message"] = (
                f"{question_echo}{qa_answer['message']}\n\n"
                "아래에서 상품을 선택하시거나, 잘 모르시면 '통합 상담'으로 진행해 주세요."
            )
        else:
            payload["message"] = f"{question_echo}{qa_answer['message']}\n\n상담은 이어서 현재 단계부터 계속 진행하겠습니다.\n\n{current_payload['message']}"
        payload["metadata"]["qa"] = qa_answer["metadata"]
        for event in reversed(qa_answer["metadata"].get("traceEvents", [])):
            payload["metadata"]["trace"].insert(0, event)
        payload["metadata"]["trace"].insert(
            0,
            {
                "stage": "QA_INTERLUDE",
                "summary": "Q&A 질문 목록으로 사용자 질문을 분류하고 원본 combined JSON의 관련 상담 문구를 근거로 짧게 답변한 뒤 현재 step으로 복귀",
                "data": qa_answer["metadata"],
            },
        )
        session.history.append(ChatTurn(role="assistant", content=payload["message"], metadata=payload["metadata"]))
        return payload

    def _qa_answer_for_message(self, session: ChatSession, message: str) -> dict[str, Any] | None:
        compound_answer = self._qa_answer_for_compound_message(session, message)
        if compound_answer:
            return compound_answer
        # 상품 설명/개요 요청은 대출금리 등 특정 카테고리 QA로 새지 않도록
        # 상품 개요(대출대상·한도·기간 요약)로 먼저 답한다.
        if self._looks_like_product_overview_request(message):
            overview = self._product_overview_answer(message)
            if overview:
                return overview
        match = self._match_qa(message, session)
        if not match:
            return None
        return self._qa_answer_from_sources(match, session, message)

    def _looks_like_product_overview_request(self, message: str) -> bool:
        text = message.lower()
        overview_terms = (
            "설명", "무슨 상품", "무슨상품", "어떤 상품", "어떤상품", "개요",
            "상세하게", "상세히", "분석", "소개", "뭐야", "뭔가요", "비교", "차이",
        )
        product_terms = (
            "상품", "전세대출", "sgi", "hug", "hf", "서울보증", "주택도시보증", "주택금융",
        )
        if not (any(term in text for term in overview_terms) and any(term in text for term in product_terms)):
            return False
        # 금리·한도·서류 등 특정 정보를 콕 집어 물으면 그 질문을 우선한다.
        # (설명/개요=힌트 없음, 비교=상품비교 만 상세 비교로 처리)
        category = self._qa_category_hint(message)
        return category is None or category == "상품비교"

    # 상품별 상세 카드 (한도·기간은 INTEGRATED/PRODUCT01, 조건은 eligibility 규칙 근거)
    # 상품별 핵심 정보(표 렌더용). 이모지는 행 라벨(정해진 항목)에만 절제해서 사용한다.
    _PRODUCT_INFO = {
        "SGI": {
            "short": "SGI",
            "limit": "무주택 최대 5억 / 1주택 최대 3억 (3사 중 최대)",
            "period": "6~36개월",
            "condition": "금융비용부담률 40% 이내 · 아파트·연립·다세대",
            "notice": "공동임차인은 비대면 진행 제한 가능",
        },
        "HUG": {
            "short": "HUG",
            "limit": "최대 4.5억 (신혼·청년 90%)",
            "period": "최대 25개월",
            "condition": "임대인 3개월 이상 소유 / 최초 수분양자 / 1년 이상 재직 중 택1",
            "notice": "공동임차인 취급 불가",
        },
        "HF": {
            "short": "HF",
            "limit": "최대 2.22억",
            "period": "6~36개월",
            "condition": "1년 이상 재직 직장인 또는 소득금액증명원 스크래핑 가능 개인사업자",
            "notice": "공동임차인 취급 불가",
        },
    }
    _PRODUCT_INFO_ROWS = (
        ("💰 한도", "limit"),
        ("🗓️ 기간", "period"),
        ("✅ 주요 조건", "condition"),
        ("⚠️ 유의사항", "notice"),
    )

    def _product_card_table(self, product_code: str) -> str:
        info = self._PRODUCT_INFO.get(product_code)
        if not info:
            return ""
        lines = ["| 항목 | 내용 |", "| --- | --- |"]
        for label, key in self._PRODUCT_INFO_ROWS:
            lines.append(f"| {label} | {info[key]} |")
        return "\n".join(lines)

    def _product_comparison_table(self, codes: tuple[str, ...] = ("SGI", "HUG", "HF")) -> str:
        codes = tuple(c for c in codes if c in self._PRODUCT_INFO)
        header = "| 구분 | " + " | ".join(self._PRODUCT_INFO[c]["short"] for c in codes) + " |"
        sep = "| --- | " + " | ".join("---" for _ in codes) + " |"
        lines = [header, sep]
        for label, key in self._PRODUCT_INFO_ROWS:
            row = f"| {label} | " + " | ".join(self._PRODUCT_INFO[c][key] for c in codes) + " |"
            lines.append(row)
        return "\n".join(lines)

    def _products_mentioned(self, message: str) -> set[str]:
        text = message.lower()
        return {
            product
            for product, aliases in self._PRODUCT_ALIASES.items()
            if any(alias in text for alias in aliases)
        }

    def _product_overview_text(self, message: str) -> tuple[str, str]:
        """(표시할 상품, 안내 문구) 반환. 특정 상품만 물으면 그 카드만, 아니면 전체 비교."""
        mentioned = self._products_mentioned(message)
        if not mentioned:
            typo = self._typo_product_in_message(message)
            if typo:
                mentioned = {typo}
        text = message.lower()
        is_comparison = any(term in text for term in ("비교", "차이", "세 상품", "3사", "3개", "모든", "전부", "각각", "전체"))
        if len(mentioned) == 1 and not is_comparison:
            code = next(iter(mentioned))
            display = self._PRODUCT_DISPLAY.get(code, code)
            message_text = (
                f"**{display} 상품 안내**\n\n"
                f"{self._product_card_table(code)}\n\n"
                "이 상품으로 진행하시려면 아래에서 선택해 주세요. 다른 상품과 비교를 원하시면 '상품 비교'라고 입력해 주세요."
            )
            return code, message_text
        message_text = (
            "**전세대출 상품 비교**\n\n"
            f"{self._product_comparison_table()}\n\n"
            "한도만 보면 SGI가 가장 크고, 재직·소득 조건이 명확하면 HF도 가능합니다. "
            "정확한 추천은 통합 상담에서 조건을 확인해 드려요."
        )
        return "INTEGRATED", message_text

    def _emit_start_product_overview(self, session: ChatSession, message: str, analysis) -> dict[str, Any] | None:
        overview = self._product_overview_answer(message)
        if not overview:
            return None
        payload = self._current_step_payload_without_history(session)
        echo_text = message if len(message) <= 48 else message[:45] + "..."
        payload["message"] = (
            f'"{echo_text}"에 대해 확인해드릴게요.\n\n{overview["message"]}\n\n'
            "아래에서 상품을 선택하시거나, 잘 모르시면 '통합 상담'으로 진행해 주세요."
        )
        payload["metadata"]["qa"] = overview["metadata"]
        for event in reversed(overview["metadata"].get("traceEvents", [])):
            payload["metadata"].setdefault("trace", []).insert(0, event)
        session.history.append(ChatTurn(role="assistant", content=payload["message"], metadata=payload["metadata"]))
        return payload

    def _product_overview_answer(self, message: str) -> dict[str, Any] | None:
        target_product, message_text = self._product_overview_text(message)
        scope = "단일 상품" if target_product != "INTEGRATED" else "전체 비교"
        return {
            "message": message_text,
            "metadata": {
                "matchedQuestion": {
                    "id": None,
                    "product": target_product,
                    "category": "상품개요",
                    "intent": "상품개요",
                },
                "traceEvents": [
                    {
                        "stage": "PRODUCT_OVERVIEW",
                        "summary": f"상품 설명/비교 요청으로 판단하여 상품 개요를 안내 ({scope})",
                        "data": {"targetProduct": target_product, "source": "INTEGRATED/PRODUCT01 한도·기간 + eligibility 조건"},
                    }
                ],
            },
        }

    def _qa_answer_for_compound_message(self, session: ChatSession, message: str) -> dict[str, Any] | None:
        sub_queries = self._split_compound_qa_queries(message)
        if len(sub_queries) < 2:
            return None

        sub_answers = []
        for index, query in enumerate(sub_queries, start=1):
            if self._looks_like_current_option(session, query) or not self._looks_like_qa_question(query):
                continue
            match = self._match_qa(query, session)
            if not match:
                continue
            answer = self._qa_answer_from_sources(match, session, query)
            if not answer:
                continue
            sub_answers.append(
                {
                    "index": index,
                    "query": query,
                    "match": match,
                    "answer": answer,
                }
            )

        if len(sub_answers) < 2:
            return None

        lines = ["질문을 나눠서 원본 상담 데이터 기준으로 안내드릴게요."]
        for item in sub_answers:
            title = self._compound_sub_answer_title(item["query"], item["match"])
            body = self._strip_qa_intro(item["answer"]["message"])
            lines.extend(["", f"{item['index']}. {title}", body])

        trace_events = [
            {
                "stage": "COMPOUND_QA_SPLIT",
                "summary": "복합질의를 독립 Q&A 검색 단위로 분해",
                "data": {
                    "originalMessage": message,
                    "subQueries": sub_queries,
                    "answeredSubQueries": [
                        {
                            "index": item["index"],
                            "query": item["query"],
                            "matchedQuestionId": item["match"].get("id"),
                            "product": item["match"].get("product"),
                            "category": item["match"].get("category"),
                            "intent": item["match"].get("intent"),
                        }
                        for item in sub_answers
                    ],
                    "policyPack": self.policy.summary(),
                },
            },
            {
                "stage": "SUB_QA_RETRIEVAL",
                "summary": "분해된 각 질의별 Q&A 및 원본 combined JSON source 검색 결과",
                "data": [
                    {
                        "query": item["query"],
                        "matchedQuestion": item["answer"]["metadata"].get("matchedQuestion"),
                        "sourceSnippets": item["answer"]["metadata"].get("sourceSnippets", []),
                    }
                    for item in sub_answers
                ],
            },
            {
                "stage": "COMPOUND_QA_SYNTHESIS",
                "summary": "각 sub-answer를 서로 섞지 않고 하나의 고객 응답으로 합성",
                "data": {
                    "message": "\n".join(lines),
                },
            },
        ]

        return {
            "message": "\n".join(lines),
            "metadata": {
                "matchedQuestion": {
                    "id": "COMPOUND",
                    "product": "COMPOUND",
                    "category": "복합질의",
                    "intent": "복합질의분해",
                    "angle": None,
                    "userQuestion": message,
                    "score": None,
                    "stage1Score": None,
                    "candidateIds": [item["match"].get("id") for item in sub_answers],
                    "subQuestions": [
                        {
                            "query": item["query"],
                            "matchedQuestion": item["answer"]["metadata"].get("matchedQuestion"),
                        }
                        for item in sub_answers
                    ],
                },
                "answerSource": "compound Q&A split + Q&A_jeonsae_loan questions + combined JSON botMessage",
                "sourceSnippets": [
                    snippet
                    for item in sub_answers
                    for snippet in item["answer"]["metadata"].get("sourceSnippets", [])
                ],
                "traceEvents": trace_events,
                "returnStepId": session.current_step_id,
            },
        }

    def _split_compound_qa_queries(self, message: str) -> list[str]:
        normalized = re.sub(r"\s+", " ", message).strip()
        if not normalized:
            return []
        parts = [
            part.strip(" ,.;")
            for part in re.split(r"\s*(?:그리고|또한|또|\\+|/)\s*", normalized)
            if part.strip(" ,.;")
        ]
        if len(parts) < 2:
            question_parts = [part.strip(" ,.;") for part in re.split(r"(?<=[?？])\s+", normalized) if part.strip(" ,.;")]
            parts = question_parts if len(question_parts) > 1 else [normalized]
        return parts[:4]

    def _compound_sub_answer_title(self, query: str, match: dict[str, Any]) -> str:
        tokens = self._qa_tokens(query)
        if tokens & {"kb시세", "시세", "신축", "빌라"}:
            return "신축 빌라·KB시세 없음"
        if tokens & {"잔금", "2주", "10영업일", "심사"}:
            return "잔금일·심사 시기"
        intent = str(match.get("intent") or "문의")
        category = str(match.get("category") or "관련")
        return f"{category} / {intent}"

    def _strip_qa_intro(self, message: str) -> str:
        lines = [line for line in message.splitlines() if line.strip()]
        if not lines:
            return message.strip()
        first = lines[0]
        if "원본 상담 데이터 기준" in first and ("질문으로 확인" in first or "관련" in first):
            return "\n".join(lines[1:]).strip()
        return "\n".join(lines).strip()

    def _looks_like_qa_question(self, message: str) -> bool:
        normalized = message.strip().lower()
        if not normalized:
            return False
        if "?" in normalized:
            return True
        question_tokens = (
            "알려줘",
            "궁금",
            "설명",
            "비교",
            "분석",
            "상세",
            "자세",
            "차이",
            "추천",
            "알고 싶",
            "문의",
            "가능",
            "되나",
            "돼",
            "될까",
            "되나요",
            "됩니까",
            "얼마",
            "한도",
            "금리",
            "언제",
            "어떻게",
            "어디",
            "누구",
            "무엇",
            "뭐",
            "왜",
            "심사",
            "결과",
            "기간",
            "서류",
            "조건",
            "맞죠",
            "맞나요",
            "맞지",
            "맞나",
            "거죠",
            "건가",
        )
        return any(token in normalized for token in question_tokens)

    _CONDITION_SLOT_KEYS = {
        "home_ownership", "contract_status", "paid_deposit_5_percent", "employment_type",
        "co_tenant", "housing_type", "regulated_area_current", "income_certificate_scraping_available",
        "lease_deposit",
    }

    def _describes_conditions(self, nlu_slots: dict[str, Any], message: str) -> bool:
        """첫 메시지에서 자기 상황(조건)을 제시했는지 판단. 설명/비교 요청은 제외."""
        if self._looks_like_product_overview_request(message):
            return False
        return bool(self._CONDITION_SLOT_KEYS & set(nlu_slots or {}))

    def _looks_like_product_recommendation(self, message: str) -> bool:
        """고객이 자신의 조건을 제시하며 맞는 상품 추천을 원하는 의도인지 감지."""
        normalized = message.strip().lower()
        patterns = (
            "어떤 대출",
            "어떤 전세대출",
            "어떤 상품",
            "어떤 걸 받",
            "어떤 거 받",
            "맞는 대출",
            "맞는 상품",
            "맞을까요",
            "적합한 상품",
            "적합한 대출",
            "추천해줘",
            "추천해주세요",
            "추천 부탁",
            "어떤 게 좋",
            "뭐가 맞",
            "뭐가 좋",
            "어떤 걸 선택",
        )
        return any(pat in normalized for pat in patterns)

    def _handle_product_recommendation(self, session: ChatSession, message: str) -> dict[str, Any] | None:
        """상품 추천 요청을 Q&A보다 우선 처리. 슬롯 추출 후 통합 플로우로 라우팅."""
        if not session.current_step_id:
            return None
        if self._is_integrated_virtual_step(session.current_step_id):
            return None

        product = self.kb.get_product(session.product_code)
        step = self._find_step(product, session.current_step_id)

        options = (step.get("userAction") or {}).get("options") or []
        integrated_option = next((o for o in options if o.get("routingType") == "integrated"), None)
        if not integrated_option:
            return None

        analysis = self.nlu.analyze(
            message, session.model_provider, current_step=step, known_slots=session.slots
        )
        slot_analysis = self._slot_analysis_for_current_step(session, message, step, analysis)
        nlu_slots = self._validated_nlu_slots(analysis.slots, message)
        slot_nlu_slots = self._validated_nlu_slots(slot_analysis.slots, message)
        self._merge_slots(session, nlu_slots)
        self._merge_slots(session, slot_nlu_slots)
        self._merge_slots(session, self._price_lookup_slots(message, session))

        session.history.append(
            ChatTurn(role="user", content=message, metadata={"nlu": self._analysis_metadata(analysis)})
        )

        missing = [code for code in ("HUG", "SGI", "HF") if not self.kb.product_exists(code)]
        if missing:
            raise MissingProductFlow(missing[0], f"{missing[0]}_combined.json")

        session.current_step_id = self._next_integrated_step(session.slots)
        recap_slots = {**nlu_slots, **slot_nlu_slots}
        recap = self._build_slot_recap_prefix(recap_slots) if recap_slots else ""

        if session.current_step_id == INTEGRATED_INELIGIBLE_STEP_ID:
            session.is_terminal = True
            payload = self._emit_integrated_ineligible(
                session,
                decision={
                    "phase": "product_recommendation_route",
                    "previousStepId": step.get("stepId"),
                    "slotStore": session.slots,
                },
            )
        else:
            payload = self._emit_integrated_virtual_step(
                session,
                decision={
                    "phase": "product_recommendation_route",
                    "previousStepId": step.get("stepId"),
                    "matchedNextStepId": session.current_step_id,
                    "slotStore": session.slots,
                },
            )

        if recap:
            self._prepend_message_prefix(payload, recap, session)
        return payload

    def _build_slot_recap_prefix(self, slots: dict[str, Any]) -> str:
        LABELS: dict[str, str] = {
            "region": "지역",
            "housing_type": "주택 유형",
            "lease_deposit": "전세 보증금",
            "home_ownership": "주택 소유",
            "balance_date": "잔금일",
            "contract_status": "계약 상태",
            "paid_deposit_5_percent": "계약금 5% 납부",
            "employment_type": "고용 형태",
            "employment_period": "재직 기간",
            "income_certificate_scraping_available": "소득금액증명원 스크래핑",
            "co_tenant": "공동임차인",
            "regulated_area_current": "규제지역 여부",
        }
        VALUE_LABELS: dict[str, dict] = {
            "home_ownership": {
                "none": "무주택자", "one_house": "1주택자", "multi_house": "다주택자",
                "무주택": "무주택자", "1주택": "1주택자", "2주택": "2주택자",
            },
            "regulated_area_current": {True: "현재 규제지역", False: "현재 규제지역 아님"},
            "employment_type": {"employee": "직장인", "business_owner": "사업자", "none": "무직"},
            "paid_deposit_5_percent": {True: "납부 완료", False: "미납부"},
            "income_certificate_scraping_available": {True: "가능", False: "불가"},
            "co_tenant": {True: "있음", False: "없음"},
            "contract_status": {
                "contracted": "계약 완료",
                "not_contracted": "미계약",
                "not_confirmed_continue": "미계약(상담 계속)",
                "will_restart_after_contract": "미계약(계약 후 진행)",
            },
        }
        parts: list[str] = []
        for k, v in slots.items():
            # 라벨이 정의되지 않은 내부 슬롯(property_query, __assumed_items__ 등)은
            # 사용자에게 raw 값이 노출되지 않도록 리캡에서 제외한다.
            if k not in LABELS:
                continue
            label = LABELS[k]
            vmap = VALUE_LABELS.get(k, {})
            if v in vmap:
                display = vmap[v]
            elif k == "lease_deposit" and isinstance(v, (int, float)):
                display = f"{int(v):,}원"
            else:
                display = str(v)
            parts.append(f"• {label}: {display}")
        if not parts:
            return ""
        if len(parts) == 1:
            return f"말씀하신 {parts[0][2:]}을(를) 확인했습니다."
        return "말씀하신 조건을 확인했습니다:\n" + "\n".join(parts)

    def _prepend_message_prefix(
        self, payload: dict[str, Any], prefix: str, session: ChatSession
    ) -> dict[str, Any]:
        payload["message"] = prefix + "\n\n" + payload["message"]
        for turn in reversed(session.history):
            if turn.role == "assistant":
                turn.content = payload["message"]
                break
        return payload

    def _current_step_payload_without_history(self, session: ChatSession) -> dict[str, Any]:
        if self._is_integrated_virtual_step(session.current_step_id):
            return self._build_integrated_virtual_payload(session)
        product = self.kb.get_product(session.product_code)
        step = self._find_step(product, session.current_step_id or "")
        return self._step_payload(
            session,
            step,
            decision={
                "phase": "qa_return_to_current_step",
                "currentStepId": session.current_step_id,
                "slotStore": session.slots,
            },
        )

    def _current_section(self, session: ChatSession) -> str | None:
        if self._is_integrated_virtual_step(session.current_step_id):
            virtual = INTEGRATED_VIRTUAL_STEPS.get(session.current_step_id or "")
            if virtual:
                return str(virtual.get("section") or "")
            if session.current_step_id == INTEGRATED_COMMON_CONDITION_STEP_ID:
                return "CUSTOMER"
            return None
        try:
            product = self.kb.get_product(session.product_code)
            step = self._find_step(product, session.current_step_id or "")
        except Exception:
            return None
        return step.get("section")

    def _complete_qa_with_timeout(self, provider: str, client, system_prompt: str, user_prompt: str) -> str:
        timeout_seconds = self._qa_timeout_seconds(provider)
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(client.complete, system_prompt, user_prompt)
        try:
            return future.result(timeout=timeout_seconds)
        except TimeoutError as exc:
            future.cancel()
            raise TimeoutError(f"Q&A LLM request timed out after {timeout_seconds:g}s") from exc
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def _qa_timeout_seconds(self, provider: str) -> float:
        if provider == "gemma":
            return float(os.getenv("GEMMA_QA_LLM_TIMEOUT_SECONDS", os.getenv("GEMMA_LLM_TIMEOUT_SECONDS", "45")))
        return float(os.getenv("QA_LLM_TIMEOUT_SECONDS", os.getenv("LLM_TIMEOUT_SECONDS", "12")))

    def _parse_json_object(self, raw: str) -> dict[str, Any]:
        text = raw.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?", "", text).strip()
            text = re.sub(r"```$", "", text).strip()
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end >= start:
            text = text[start : end + 1]
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("Expected a JSON object")
        return parsed

    def _looks_like_current_option(self, session: ChatSession, message: str) -> bool:
        normalized = message.strip().lower()
        if not normalized:
            return False
        if self._is_integrated_virtual_step(session.current_step_id):
            return self._integrated_option_index(session.current_step_id or "", message) is not None
        product = self.kb.get_product(session.product_code)
        step = self._find_step(product, session.current_step_id or "")
        index, _ = self._matched_step_option(step, message)
        return index is not None

    def _integrated_step_for_nlu(self, step_id: str) -> dict[str, Any] | None:
        if step_id == INTEGRATED_COMMON_CONDITION_STEP_ID:
            message, options = self._split_numbered_options(self._fewshot_assistant_content("FS04"))
            return {
                "stepId": step_id,
                "section": "CUSTOMER",
                "botMessage": message,
                "userAction": {"type": "options", "options": options},
            }
        virtual = INTEGRATED_VIRTUAL_STEPS.get(step_id)
        if not virtual:
            return None
        return {
            "stepId": step_id,
            "section": virtual.get("section"),
            "botMessage": virtual.get("message"),
            "userAction": {
                "type": "options",
                "options": [{"label": option.get("label", "")} for option in virtual.get("options", [])],
            },
        }

    def _slot_analysis_for_current_step(
        self,
        session: ChatSession,
        message: str,
        step: dict[str, Any] | None,
        analysis,
    ):
        if step is None:
            return analysis
        if analysis.source != "option:deterministic":
            return analysis
        return self.nlu.analyze(
            message,
            session.model_provider,
            current_step=step,
            known_slots=session.slots,
            allow_deterministic=False,
        )

    def _apply_current_step_answer_before_qa(self, session: ChatSession, message: str) -> dict[str, Any] | None:
        if not session.current_step_id:
            return None
        if self._is_integrated_virtual_step(session.current_step_id):
            return self._apply_integrated_answer_before_qa(session, message)
        return self._apply_product_answer_before_qa(session, message)

    def _apply_integrated_answer_before_qa(self, session: ChatSession, message: str) -> dict[str, Any] | None:
        step_id = session.current_step_id or ""
        if step_id == INTEGRATED_INELIGIBLE_STEP_ID:
            return None
        analysis = self.nlu.analyze(
            message,
            session.model_provider,
            current_step=self._integrated_step_for_nlu(step_id),
            known_slots=session.slots,
            allow_deterministic=False,
        )
        # 사용자가 "3"처럼 명시적으로 번호를 고른 경우, LLM NLU가 다른 번호로 오분류하더라도
        # 정확한 숫자 선택을 우선한다. (예: 상품 선택 메뉴에서 "3"을 골랐는데 NLU가 1로 잘못 판단해
        # 엉뚱한 상품으로 라우팅되던 문제 방지)
        option_index = self._integrated_exact_option_index(step_id, message) or self._validated_integrated_option_index(step_id, analysis)
        before = {"productCode": session.product_code, "stepId": step_id, "slots": dict(session.slots)}
        self._merge_slots(session, self._validated_nlu_slots(analysis.slots, message))
        self._merge_slots(session, self._slots_from_integrated_answer(step_id, option_index))

        action: dict[str, Any] = {
            "scope": "integrated_virtual_step",
            "previous": before,
            "nlu": self._analysis_metadata(analysis),
            "optionIndex": option_index,
            "slotStoreAfterMerge": dict(session.slots),
        }
        if step_id == INTEGRATED_PRODUCT_SELECT_STEP_ID and option_index:
            virtual = INTEGRATED_VIRTUAL_STEPS[INTEGRATED_PRODUCT_SELECT_STEP_ID]
            option = virtual["options"][option_index - 1] if 1 <= option_index <= len(virtual["options"]) else None
            if option and option.get("routingType") == "productFlow":
                product_code = option["productCode"]
                session.product_code = product_code
                session.current_step_id = option.get("targetEntryStepId") or "PRODUCT01"
                relation_flow = self._relation_flow_for_entry(product_code, "PRODUCT")
                session.flow_state = {
                    "entrySection": "PRODUCT",
                    "sectionOrder": (relation_flow or {}).get("sectionOrder") or [],
                    "redirectMessage": None,
                    "redirectShown": False,
                }
                action["routedProduct"] = product_code
                action["nextStepId"] = session.current_step_id
                action["consumedTurn"] = True
                return action

        relevant_slots = self._integrated_relevant_slots(step_id, analysis.slots)
        next_step_id = self._next_integrated_step(session.slots, after_step_id=step_id)
        if option_index or relevant_slots:
            session.current_step_id = next_step_id
            action["nextStepId"] = next_step_id
            return action
        return None

    def _apply_product_answer_before_qa(self, session: ChatSession, message: str) -> dict[str, Any] | None:
        product = self.kb.get_product(session.product_code)
        step = self._find_step(product, session.current_step_id or "")
        exact_option_index, _ = self._matched_step_option(step, message)
        if self._single_progress_option(step) and exact_option_index is None:
            return None
        analysis = self.nlu.analyze(
            message,
            session.model_provider,
            current_step=step,
            known_slots=session.slots,
            allow_deterministic=False,
        )
        option_index = analysis.option_index
        if option_index is None:
            option_index = exact_option_index
        if not analysis.slots and option_index is None:
            return None

        before = {"productCode": session.product_code, "stepId": session.current_step_id, "slots": dict(session.slots)}
        resolver_message = str(option_index) if option_index else message
        self._merge_slots(session, self._validated_nlu_slots(analysis.slots, message))
        self._merge_slots(session, self._slots_from_step_answer(step, resolver_message))
        next_step_id = self._resolve_next_step(product, step, resolver_message, session)
        selected_api_call = self._selected_api_call(product, step, resolver_message)
        action = {
            "scope": "product_flow_step",
            "previous": before,
            "nlu": self._analysis_metadata(analysis),
            "optionIndex": option_index,
            "resolverMessage": resolver_message,
            "slotStoreAfterMerge": dict(session.slots),
        }
        if next_step_id:
            self._set_pending_api_call(session, selected_api_call)
            final_step_id, auto_skipped_steps = self._advance_known_steps(product, next_step_id, session)
            session.current_step_id = final_step_id
            action["matchedNextStepId"] = next_step_id
            action["autoSkippedSteps"] = auto_skipped_steps
            action["nextStepId"] = final_step_id
        return action

    def _prepend_trace_event(self, payload: dict[str, Any], event: dict[str, Any]) -> None:
        metadata = payload.setdefault("metadata", {})
        trace = metadata.setdefault("trace", [])
        trace.insert(0, event)

    def _match_qa(self, message: str, session: ChatSession) -> dict[str, Any] | None:
        provider = (session.model_provider or "mock").strip().lower()
        retrieval_message = self._qa_retrieval_message(message, session)
        if provider != "mock":
            try:
                plan = self._llm_qa_plan(message, session, provider)
                if not plan.get("is_qa"):
                    if retrieval_message == message:
                        return None
                    plan = self._llm_qa_plan(retrieval_message, session, provider)
                    if not plan.get("is_qa"):
                        return None
                match = self._react_qa_match(retrieval_message, session.product_code, provider, plan)
                if match:
                    return match
            except Exception:
                pass
        return self._keyword_match_qa(retrieval_message, session.product_code)

    def _llm_qa_plan(self, message: str, session: ChatSession, provider: str) -> dict[str, Any]:
        system_prompt = (
            "너는 전세대출 상담 플로우 중간에 들어온 사용자 발화가 Q&A 인터럽트인지 판단하는 ReACT planner다. "
            "답변을 생성하지 말고 retrieval 계획 JSON만 출력한다. "
            "현재 step 선택지를 고른 발화가 아니라 상품/조건/서류/한도/금리/심사/유의사항에 대한 질문이면 is_qa=true다. "
            "product, category, intent, query, search_terms는 원본 Q&A와 combined JSON 검색에 쓸 근거 중심 표현으로 작성한다. "
            "확실하지 않은 값은 null로 둔다. JSON 객체 하나만 출력한다."
        )
        categories = sorted({str(item.get("category")) for item in self.kb.qa.get("questions", []) if item.get("category")})
        intents = sorted({str(item.get("intent")) for item in self.kb.qa.get("questions", []) if item.get("intent")})
        prompt = json.dumps(
            {
                "task": "Plan retrieval for a possible lease-loan Q&A interlude.",
                "output_schema": {
                    "is_qa": "boolean",
                    "product": "HUG | SGI | HF | COMMON | COMPARE | null",
                    "category": categories,
                    "intent": intents,
                    "query": "short Korean retrieval query",
                    "search_terms": ["3 to 10 Korean keywords or synonyms for retrieval"],
                    "must_include": ["terms that must appear in a valid source, if any"],
                    "must_not_include": ["terms that would indicate a wrong source, if any"],
                    "reason": "brief reason",
                },
                "current_context": {
                    "product_code": session.product_code,
                    "step_id": session.current_step_id,
                    "section": self._current_section(session),
                    "known_slots": session.slots,
                    "recent_qa_context": self._recent_qa_context(session),
                },
                "policy_pack": {
                    "qa_retrieval": self.policy.qa_retrieval,
                    "rule": "policy few-shot에서 현재 step 답변으로 판단되는 발화는 is_qa=false로 둔다.",
                },
                "user_message": message,
            },
            ensure_ascii=False,
        )
        client = build_llm_client(provider)
        raw = self._complete_qa_with_timeout(provider, client, system_prompt, prompt)
        parsed = self._parse_json_object(raw)
        parsed.setdefault("search_terms", [])
        parsed.setdefault("must_include", [])
        parsed.setdefault("must_not_include", [])
        parsed["llmRawResponse"] = raw
        return parsed

    def _react_qa_match(
        self,
        message: str,
        current_product_code: str,
        provider: str,
        plan: dict[str, Any],
    ) -> dict[str, Any] | None:
        terms = self._qa_plan_terms(message, plan)
        product_hint = str(plan.get("product") or "")
        candidates = self.qa_index.search_qa(message, plan=plan, current_product_code=current_product_code, limit=10)
        if not candidates or candidates[0]["score"] < 0.34:
            candidates = self._scan_qa_chunks(terms, product_hint, chunk_size=40, limit=10)
        if not candidates:
            return None

        selected_id = self._llm_select_qa_candidate(message, provider, plan, candidates)
        selected = None
        if selected_id:
            selected = next((item for item in candidates if item.get("id") == selected_id), None)
        selected = selected or candidates[0]
        if selected["score"] < 0.18:
            return None
        candidate_summaries = self._qa_candidate_summaries(candidates)
        selected["score"] = round(float(selected["score"]), 4)
        selected["stage1Score"] = selected["score"]
        # QAdataSet 출처 후보는 "id"가 아니라 "no" 필드만 가지고 있을 수 있어 .get()으로 안전하게 접근한다.
        selected["candidateIds"] = [item.get("id") for item in candidates[:5]]
        selected["matchDebug"] = {
            "mode": "llm_react_retrieval",
            "plan": {key: value for key, value in plan.items() if key != "llmRawResponse"},
            "llmRawResponse": plan.get("llmRawResponse"),
            "retrievalTerms": sorted(terms),
            "retrievalPass": selected.get("retrievalPass"),
            "selectedBy": "llm_judge" if selected_id else "top_score_fallback",
            "currentProductCode": current_product_code,
            "qaCandidates": candidate_summaries,
            "selectedQuestionId": selected.get("id"),
        }
        return selected

    def _keyword_match_qa(self, message: str, current_product_code: str) -> dict[str, Any] | None:
        plan = {
            "product": self._explicit_product_in_message(message) or ("COMMON" if self._common_product_scope_in_message(message) else ""),
            "category": self._qa_category_hint(message) or "",
            "intent": self._qa_intent_hint(message) or "",
            "query": message,
            "search_terms": list(self.qa_index.tokens(message)),
        }
        candidates = self.qa_index.search_qa(message, plan=plan, current_product_code=current_product_code, limit=10)
        if not candidates:
            return None
        best = candidates[0]
        if best["score"] < QA_MATCH_MIN_SCORE:
            return None
        # QAdataSet 출처 후보는 "id"가 아니라 "no" 필드만 가지고 있을 수 있어 .get()으로 안전하게 접근한다.
        best["candidateIds"] = [item.get("id") for item in candidates[:5]]
        best["matchDebug"] = {
            "mode": "qa_index_fallback",
            "plan": plan,
            "candidateIds": best["candidateIds"],
            "qaCandidates": self._qa_candidate_summaries(candidates),
            "selectedQuestionId": best.get("id"),
            "overlap": best.get("overlap", []),
        }
        return best

    def _qa_candidate_summaries(self, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "id": item.get("id"),
                "product": item.get("product"),
                "category": item.get("category"),
                "intent": item.get("intent"),
                "score": item.get("score"),
                "question": item.get("user_question"),
                "overlap": item.get("overlap", []),
            }
            for item in candidates[:8]
        ]

    def _qa_plan_terms(self, message: str, plan: dict[str, Any]) -> set[str]:
        source_parts = [message, str(plan.get("query") or ""), str(plan.get("category") or ""), str(plan.get("intent") or "")]
        for term in plan.get("search_terms") or []:
            source_parts.append(str(term))
        return self._qa_tokens(" ".join(source_parts))

    def _recent_qa_context(self, session: ChatSession) -> dict[str, Any] | None:
        for turn in reversed(session.history):
            metadata = turn.metadata or {}
            matched = (metadata.get("qa") or {}).get("matchedQuestion") if turn.role == "assistant" else None
            if not matched and turn.role == "user":
                qa_meta = metadata.get("qa") or {}
                if qa_meta.get("matchedId"):
                    matched = {
                        "id": qa_meta.get("matchedId"),
                        "product": qa_meta.get("product"),
                        "category": qa_meta.get("category"),
                        "intent": qa_meta.get("intent"),
                    }
            if matched:
                return {
                    "id": matched.get("id"),
                    "product": matched.get("product"),
                    "category": matched.get("category"),
                    "intent": matched.get("intent"),
                    "user_question": matched.get("userQuestion") or matched.get("user_question"),
                }
        return None

    def _qa_retrieval_message(self, message: str, session: ChatSession) -> str:
        recent = self._recent_qa_context(session)
        if not recent:
            return message
        tokens = self._qa_tokens(message)
        explicit_product = self._explicit_product_in_message(message)
        topic_tokens = {"한도", "금리", "기간", "서류", "심사", "계좌", "시세", "조건", "신청", "상환", "전입", "실거주"}
        is_under_specified = len(tokens) <= 6 and (not explicit_product or not (tokens & topic_tokens))
        if not is_under_specified:
            return message
        context_parts = [
            message,
            "" if explicit_product else str(recent.get("product") or ""),
            str(recent.get("category") or ""),
            str(recent.get("intent") or ""),
            str(recent.get("user_question") or ""),
        ]
        return " ".join(part for part in context_parts if part).strip()

    def _search_qa_candidates(
        self,
        terms: set[str],
        product_hint: str,
        *,
        limit: int,
        pass_name: str,
    ) -> list[dict[str, Any]]:
        scored = []
        normalized_product = product_hint.upper() if product_hint else ""
        for item in self.kb.qa.get("questions", []):
            question_tokens = self._qa_tokens(str(item.get("user_question") or ""))
            metadata_tokens = self._qa_tokens(" ".join([str(item.get("category") or ""), str(item.get("intent") or ""), str(item.get("product") or "")]))
            all_tokens = question_tokens | metadata_tokens
            overlap = terms & all_tokens
            if not overlap:
                continue
            precision = len(overlap) / max(len(terms), 1)
            recall = len(overlap) / max(len(all_tokens), 1)
            score = (precision * 0.6) + (recall * 0.4)
            product = str(item.get("product") or "")
            if normalized_product and product == normalized_product:
                score += 0.16
            elif normalized_product and product in {"COMMON", "COMPARE"}:
                score += 0.04
            elif normalized_product and product in {"HUG", "SGI", "HF"}:
                score -= 0.08
            scored.append(({**item, "score": score, "retrievalPass": pass_name, "overlap": sorted(overlap)}, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return [item for item, _ in scored[:limit]]

    def _scan_qa_chunks(
        self,
        terms: set[str],
        product_hint: str,
        *,
        chunk_size: int,
        limit: int,
    ) -> list[dict[str, Any]]:
        chunk_best: list[dict[str, Any]] = []
        questions = self.kb.qa.get("questions", [])
        for start in range(0, len(questions), chunk_size):
            chunk = questions[start : start + chunk_size]
            candidates = []
            for item in chunk:
                text = " ".join(
                    [
                        str(item.get("product") or ""),
                        str(item.get("category") or ""),
                        str(item.get("intent") or ""),
                        str(item.get("user_question") or ""),
                    ]
                )
                tokens = self._qa_tokens(text)
                overlap = terms & tokens
                if not overlap:
                    continue
                score = len(overlap) / max(len(terms), 1)
                candidates.append(({**item, "score": score, "retrievalPass": f"chunk_scan:{start}-{start + len(chunk) - 1}", "overlap": sorted(overlap)}, score))
            candidates.sort(key=lambda item: item[1], reverse=True)
            if candidates:
                chunk_best.append(candidates[0][0])
        chunk_best.sort(key=lambda item: item["score"], reverse=True)
        if not chunk_best:
            return self._search_qa_candidates(terms, product_hint, limit=limit, pass_name="full_list_scan")
        return chunk_best[:limit]

    def _llm_select_qa_candidate(
        self,
        message: str,
        provider: str,
        plan: dict[str, Any],
        candidates: list[dict[str, Any]],
    ) -> str | None:
        system_prompt = (
            "너는 전세대출 Q&A retrieval judge다. 후보 중 사용자 질문에 가장 직접적으로 부합하는 원본 Q&A id 하나를 고른다. "
            "부합 후보가 없으면 null을 반환한다. 답변을 생성하지 말고 JSON 객체 하나만 출력한다."
        )
        prompt = json.dumps(
            {
                "task": "Choose the best source Q&A candidate for the user question.",
                "user_message": message,
                "retrieval_plan": {key: value for key, value in plan.items() if key != "llmRawResponse"},
                "candidates": [
                    {
                        "id": item.get("id"),
                        "product": item.get("product"),
                        "category": item.get("category"),
                        "intent": item.get("intent"),
                        "user_question": item.get("user_question"),
                        "score": item.get("score"),
                    }
                    for item in candidates[:8]
                ],
                "output_schema": {"selected_id": "candidate id or null", "reason": "brief reason"},
            },
            ensure_ascii=False,
        )
        try:
            client = build_llm_client(provider)
            raw = self._complete_qa_with_timeout(provider, client, system_prompt, prompt)
            parsed = self._parse_json_object(raw)
            selected_id = parsed.get("selected_id")
            return str(selected_id) if selected_id else None
        except Exception:
            return None

    def _qa_category_hint(self, message: str) -> str | None:
        text = message.lower()
        if any(token in text for token in ("계좌", "통장", "입금", "임대인", "집주인")):
            return "유의사항"
        if any(token in text for token in ("투기", "투기과열", "3억", "초과")):
            return "부적합사유"
        if any(token in text for token in ("한도", "얼마", "몇 퍼센트")):
            return "대출한도"
        if any(token in text for token in ("금리", "이자", "우대")):
            return "대출금리"
        if any(token in text for token in ("서류", "제출", "팩스")):
            return "필요서류"
        if any(token in text for token in ("기간", "개월", "만기")):
            return "대출기간"
        if any(token in text for token in ("불가능", "안 되", "부적합", "공동임차")):
            return "부적합사유"
        if any(token in text for token in ("비교", "어디", "가장", "차이")):
            return "상품비교"
        if any(token in text for token in ("잔금", "심사", "신청", "계약", "조건", "가능")):
            return "신청조건"
        return None

    def _qa_intent_hint(self, message: str) -> str | None:
        text = message.lower()
        if any(token in text for token in ("계좌", "통장", "입금", "임대인", "집주인")):
            return "임대인관련"
        if any(token in text for token in ("투기", "투기과열", "3억", "초과")):
            return "자격확인"
        if any(token in text for token in ("비교", "차이", "어디", "가장")):
            return "상품비교"
        if any(token in text for token in ("한도", "얼마", "몇 퍼센트")):
            return "한도산정"
        if any(token in text for token in ("금리", "이자", "우대")):
            return "금리확인"
        if any(token in text for token in ("서류", "준비", "제출")):
            return "서류확인"
        if any(token in text for token in ("잔금", "2주", "10영업일", "언제", "얼마 전", "늦", "심사결과", "심사 결과", "바로")):
            return "시기확인"
        if any(token in text for token in ("가능", "받을 수", "신청할 수")):
            return "자격확인"
        if any(token in text for token in ("뭐", "무엇", "뜻", "같은 건가")):
            return "용어설명"
        return None

    def _explicit_product_in_message(self, message: str) -> str | None:
        text = message.lower()
        if any(token in text for token in ("hug", "주택도시보증", "주택도시보증공사")):
            return "HUG"
        if any(token in text for token in ("sgi", "서울보증", "서울보증보험")):
            return "SGI"
        if any(token in text for token in ("hf", "주택금융공사", "주금공")):
            return "HF"
        return None

    def _common_product_scope_in_message(self, message: str) -> bool:
        text = message.lower()
        return any(token in text for token in ("세 상품", "세상품", "모두", "다 안", "다 불가", "전부"))

    def _qa_tokens(self, text: str) -> set[str]:
        return self.qa_index.tokens(text)

    def _qa_answer_from_sources(self, match: dict[str, Any], session: ChatSession, user_message: str) -> dict[str, Any] | None:
        product_codes = self._qa_product_scope(str(match.get("product") or ""), session.product_code)
        snippets = []
        for product_code in product_codes:
            snippets.extend(self._qa_snippets_for_product(product_code, match, user_message, session.model_provider))
        if not snippets:
            return None

        # 매칭된 Q&A_jeonsae_loan 문항이 큐레이션된 정답(answer)을 가지고 있으면
        # 그 정답을 답변 본문으로 사용한다. (combined JSON 스니펫 재검색으로
        # 답변을 재구성하면 매칭이 정확해도 엉뚱한 플로우 문구가 섞여 나오므로,
        # 정답셋을 1차 근거로 삼는다. 스니펫은 트레이스/근거표시용으로만 유지.)
        curated = str(match.get("answer") or "").strip()
        if curated:
            return self._qa_curated_payload(match, session, user_message, snippets, curated)

        no_answer_reason = self._qa_no_answer_reason(user_message, match, snippets)
        if no_answer_reason:
            trace_events = self._qa_trace_events(match, snippets)
            trace_events.append(
                {
                    "stage": "QA_NO_ANSWER",
                    "summary": "검색된 source가 사용자 질문에 직접 답하지 못해 원본 데이터 범위 내 확인불가로 처리",
                    "data": {
                        "reason": no_answer_reason,
                        "userMessage": user_message,
                        "matchedQuestionId": match.get("id"),
                        "selectedStepIds": [item.get("stepId") for item in snippets[:3]],
                    },
                }
            )
            return {
                "message": self._qa_no_answer_message(match, no_answer_reason),
                "metadata": {
                    "matchedQuestion": {
                        "id": match.get("id"),
                        "product": match.get("product"),
                        "category": match.get("category"),
                        "intent": match.get("intent"),
                        "angle": match.get("angle"),
                        "userQuestion": match.get("user_question"),
                        "score": match.get("score"),
                        "stage1Score": match.get("stage1Score"),
                        "candidateIds": match.get("candidateIds", []),
                        "matchDebug": match.get("matchDebug", {}),
                    },
                    "answerSource": "Q&A_jeonsae_loan questions + no-answer source verifier",
                    "sourceSnippets": snippets[:3],
                    "traceEvents": trace_events,
                    "returnStepId": session.current_step_id,
                    "noAnswerReason": no_answer_reason,
                },
            }

        intro = self._qa_intro(match)
        lines = [intro]
        contextual_line = self._qa_contextual_line(match, user_message, snippets)
        if contextual_line:
            lines.append(contextual_line)
        for snippet in snippets[:3]:
            label = snippet["productCode"]
            snippet_text = self._qa_display_text(label, snippet["text"], user_message)
            if len(product_codes) > 1:
                lines.append(f"- {label}: {snippet_text}")
            else:
                lines.append(snippet_text)
        if str(match.get("intent")) in {"한도산정", "금리확인", "상품비교", "복합상황", "자격확인"}:
            lines.append("다만 고객별 가능 여부, 실제 한도, 금리, 심사 결과는 현재 상담 플로우의 필수 조건을 확인한 뒤 안내할 수 있습니다.")
        trace_events = self._qa_trace_events(match, snippets)
        return {
            "message": "\n".join(lines),
            "metadata": {
                "matchedQuestion": {
                    "id": match.get("id"),
                    "product": match.get("product"),
                    "category": match.get("category"),
                    "intent": match.get("intent"),
                    "angle": match.get("angle"),
                    "userQuestion": match.get("user_question"),
                    "score": match.get("score"),
                    "stage1Score": match.get("stage1Score"),
                    "candidateIds": match.get("candidateIds", []),
                    "matchDebug": match.get("matchDebug", {}),
                },
                "answerSource": "Q&A_jeonsae_loan questions + combined JSON botMessage",
                "sourceSnippets": snippets[:3],
                "traceEvents": trace_events,
                "returnStepId": session.current_step_id,
            },
        }

    # 상품 안내 자료에 없는(확인 불가) 질문에 공통으로 덧붙이는 상담원 안내.
    _OUT_OF_SCOPE_QA_NOTICE = (
        "해당 내용은 상품 안내 자료에서 확인되지 않는 부분이라, 정확한 안내는 영업점 또는 상담원을 통해 확인해 주세요."
    )

    def _is_no_source_answer(self, match: dict[str, Any], curated: str) -> bool:
        # Q&A 항목이 '자료에서 확인 불가'로 분류됐거나, 답변 본문이 그렇게 시작하면 자료 밖 질문으로 본다.
        if str(match.get("answer_status")) == "source_not_found":
            return True
        return str(curated).strip().startswith("자료에서 확인할 수 없")

    def _qa_curated_payload(
        self,
        match: dict[str, Any],
        session: ChatSession,
        user_message: str,
        snippets: list[dict[str, Any]],
        curated: str,
    ) -> dict[str, Any]:
        lines = [self._qa_intro(match), curated]
        if str(match.get("intent")) in {"한도산정", "금리확인", "상품비교", "복합상황", "자격확인"}:
            lines.append("다만 고객별 가능 여부, 실제 한도, 금리, 심사 결과는 현재 상담 플로우의 필수 조건을 확인한 뒤 안내할 수 있습니다.")
        # 자료 밖(확인 불가) 질문이면 공통 상담원 안내를 덧붙인다(이미 상담원 안내가 있으면 생략).
        if self._is_no_source_answer(match, curated) and "상담원" not in curated:
            lines.append(self._OUT_OF_SCOPE_QA_NOTICE)
        trace_events = self._qa_trace_events(match, snippets)
        trace_events.append(
            {
                "stage": "QA_CURATED_ANSWER",
                "summary": "매칭된 Q&A_jeonsae_loan 문항의 큐레이션된 answer를 정답 본문으로 사용",
                "data": {
                    "matchedQuestionId": match.get("id"),
                    "answerStatus": match.get("answer_status"),
                    "answer": curated,
                    "userMessage": user_message,
                },
            }
        )
        return {
            "message": "\n\n".join(lines),
            "metadata": {
                "matchedQuestion": {
                    "id": match.get("id"),
                    "product": match.get("product"),
                    "category": match.get("category"),
                    "intent": match.get("intent"),
                    "angle": match.get("angle"),
                    "userQuestion": match.get("user_question"),
                    "score": match.get("score"),
                    "stage1Score": match.get("stage1Score"),
                    "candidateIds": match.get("candidateIds", []),
                    "matchDebug": match.get("matchDebug", {}),
                },
                "answerSource": "Q&A_jeonsae_loan curated answer",
                "answerStatus": match.get("answer_status"),
                "sourceSnippets": snippets[:3],
                "traceEvents": trace_events,
                "returnStepId": session.current_step_id,
            },
        }

    def _qa_no_answer_reason(self, user_message: str, match: dict[str, Any], snippets: list[dict[str, Any]]) -> str | None:
        query = user_message.lower()
        query_tokens = self._qa_tokens(" ".join([user_message, str(match.get("user_question") or "")]))
        snippet_text = " ".join(str(item.get("text") or "") for item in snippets[:3]).lower()
        snippet_tokens = self._qa_tokens(snippet_text)

        asks_rate = bool(query_tokens & {"금리", "이자", "우대", "할인"})
        if not asks_rate:
            return None

        direct_rate_tokens = {"금리", "이자", "우대", "할인"}
        if not (snippet_tokens & direct_rate_tokens):
            return "금리/우대 질문으로 분류됐지만 선택된 원본 source에 금리·우대 관련 직접 근거가 없습니다."

        asks_specific_discount = "0.2" in query or "0.2%" in query or bool(query_tokens & {"우대", "할인"})
        if asks_specific_discount and not any(token in snippet_text for token in ("0.2", "우대", "할인")):
            return "특정 금리 우대 또는 할인 조건을 묻고 있으나 선택된 원본 source에 해당 우대 조건 근거가 없습니다."

        asks_product_specific_rate = bool(query_tokens & {"hf", "sgi", "hug", "주택금융공사", "서울보증", "주택도시보증"})
        asks_lower_rate_condition = any(token in query for token in ("낮아지는", "낮아져", "더 낮", "할인", "우대"))
        if asks_specific_discount and asks_product_specific_rate and asks_lower_rate_condition:
            explicit_product_supported = any(token in snippet_text for token in ("hf", "주택금융공사", "sgi", "서울보증", "hug", "주택도시보증"))
            if not explicit_product_supported:
                return "특정 상품의 금리 우대 조건을 묻고 있으나 선택된 원본 source가 해당 상품 전용 조건을 직접 설명하지 않습니다."

        asks_business_location = bool(query_tokens & {"사업장", "제주", "소재지"})
        if asks_business_location and not (snippet_tokens & {"사업장", "제주", "소재지"}):
            return "사업장 소재지와 임차주택 지역에 따른 금리 차이를 묻고 있으나 선택된 원본 source에 해당 조건 근거가 없습니다."

        if "규제 대상 지역" in snippet_text and asks_rate:
            return "선택된 source가 규제지역 자격 확인 문구라 금리/우대 질문의 직접 답변으로 보기 어렵습니다."

        return None

    def _qa_no_answer_message(self, match: dict[str, Any], reason: str) -> str:
        product = str(match.get("product") or "")
        category = str(match.get("category") or "관련")
        prefix = f"{product} {category} 관련 질문으로 확인했습니다." if product else f"{category} 관련 질문으로 확인했습니다."
        return (
            f"{prefix} 다만 원본 상담 데이터 범위에서 해당 조건을 직접 확인할 수 있는 근거를 찾지 못했습니다.\n"
            "따라서 현재 데이터만으로 금리 우대 여부나 적용 폭을 확정해 안내하지 않겠습니다.\n"
            f"확인 불가 사유: {reason}\n\n"
            f"{self._OUT_OF_SCOPE_QA_NOTICE}"
        )

    def _qa_contextual_line(self, match: dict[str, Any], user_message: str, snippets: list[dict[str, Any]]) -> str:
        tokens = self._qa_tokens(" ".join([user_message, str(match.get("user_question") or "")]))
        if tokens & {"kb시세", "시세", "신축", "빌라"}:
            return "KB시세가 없다는 이유만으로 바로 불가라고 단정하지 않고, 주택 유형과 상품별 확인 경로를 나눠 봐야 합니다."
        if tokens & {"오피스텔", "주거용오피스텔"}:
            return "오피스텔은 상품별 주택유형 및 시세조회 가능 범위를 나눠 확인해야 합니다."
        return ""

    def _qa_display_text(self, product_code: str, text: str, user_message: str) -> str:
        cleaned = re.sub(r"\s+", " ", text).strip()
        cleaned = cleaned.removeprefix("- ").strip()
        tokens = self._qa_tokens(user_message)
        if product_code == "HF" and tokens & {"개인사업자", "개인사업", "사업자"}:
            if "소득금액증명원" in cleaned or "스크래핑" in cleaned:
                return "HF는 개인사업자도 신청 가능 대상에 포함될 수 있지만, 원본 기준으로는 소득금액증명원 스크래핑이 가능한 개인사업자여야 합니다."
        if tokens & {"잔금", "2주", "10영업일", "심사"}:
            start_positions = [
                pos
                for marker in ("심사 기간", "대출심사", "자금이 필요한")
                for pos in [cleaned.find(marker)]
                if pos >= 0
            ]
            if start_positions:
                cleaned = cleaned[min(start_positions) :].strip()
            cleaned = re.sub(r"바로\s*(?:상담\s*)?신청하기\s*/?\s*", "", cleaned).strip()
            cleaned = re.sub(r"상담정보\s+저장하고,\s*나중에\s*신청하기\s*/?\s*", "", cleaned).strip()
        if tokens & {"kb시세", "시세", "신축", "빌라"}:
            if product_code == "SGI" and "국토교통부 공시 공동주택가격 조회" in cleaned:
                return "빌라가 연립/다세대에 해당하면 KB시세가 아니라 국토교통부 공시 공동주택가격 조회 흐름으로 확인할 수 있고, 등기사항증명서 조회 및 권리침해 여부 확인이 필요합니다."
            if product_code == "HUG" and "전세권리보험" in cleaned:
                return "신축 등 소유기간/권리관계 이슈가 있으면 전세권리보험 가입 심사 가능 여부 확인이 필요하며, 가입이 되지 않으면 취급이 어려울 수 있습니다."
            if product_code == "HF" and "현장조사" in cleaned:
                return "빌라/연립 등 공부상 주택은 대상에 포함될 수 있고, 주택에 따라 현장조사 후 대출대상 여부 확인이 가능한 경우가 있습니다."
        return cleaned

    def _qa_trace_events(self, match: dict[str, Any], snippets: list[dict[str, Any]]) -> list[dict[str, Any]]:
        debug = match.get("matchDebug") or {}
        plan = debug.get("plan") or {}
        return [
            {
                "stage": "QA_REACT_PLAN",
                "summary": "LLM 또는 fallback이 Q&A 여부와 product/category/intent/query/search_terms를 계획",
                "data": {
                    "mode": debug.get("mode"),
                    "plan": plan,
                    "selectedQuestionId": debug.get("selectedQuestionId") or match.get("id"),
                    "llmRawResponse": debug.get("llmRawResponse"),
                    "policyPack": self.policy.summary(),
                },
            },
            {
                "stage": "QA_INDEX_SEARCH",
                "summary": "Q&A_jeonsae_loan.json 인덱스에서 후보 질문을 검색하고 최종 질문을 선택",
                "data": {
                    "selected": {
                        "id": match.get("id"),
                        "product": match.get("product"),
                        "category": match.get("category"),
                        "intent": match.get("intent"),
                        "question": match.get("user_question"),
                        "score": match.get("score"),
                    },
                    "candidates": debug.get("qaCandidates") or [],
                    "candidateIds": match.get("candidateIds", []),
                },
            },
            {
                "stage": "QA_SOURCE_RETRIEVAL",
                "summary": "선택된 Q&A를 근거로 product combined JSON step 인덱스에서 답변 source 후보를 검색",
                "data": {
                    "selectedSnippets": [
                        {
                            "productCode": item.get("productCode"),
                            "stepId": item.get("stepId"),
                            "section": item.get("section"),
                            "score": item.get("score"),
                            "sourceSearch": item.get("sourceSearch"),
                            "text": item.get("text"),
                        }
                        for item in snippets[:3]
                    ],
                    "retrievalByProduct": [item.get("retrievalTrace") for item in snippets if item.get("retrievalTrace")],
                },
            },
            {
                "stage": "QA_SOURCE_VERIFY",
                "summary": "source verifier가 질문에 직접 답하는 원본 문구인지 검증하고 부적합 시 broad scan으로 재검색",
                "data": {
                    "selectedStepIds": [item.get("stepId") for item in snippets[:3]],
                    "selectedFrom": [item.get("retrievalTrace", {}).get("selectedFrom") for item in snippets[:3]],
                    "rejectedOrRetried": [
                        item.get("retrievalTrace")
                        for item in snippets
                        if item.get("retrievalTrace", {}).get("broadCandidates")
                    ],
                },
            },
        ]

    def _qa_intro(self, match: dict[str, Any]) -> str:
        product = str(match.get("product") or "")
        category = str(match.get("category") or "관련")
        intent = str(match.get("intent") or "문의")
        if product == "COMPARE":
            return f"상품 비교 관련 질문으로 확인했습니다. 원본 상담 데이터 기준으로 {category} 내용을 짧게 안내드릴게요."
        if product == "COMMON":
            return f"공통 {category} 관련 질문으로 확인했습니다. 원본 상담 데이터 기준으로 짧게 안내드릴게요."
        return f"{product} {category} 관련 {intent} 질문으로 확인했습니다. 원본 상담 데이터 기준으로 짧게 안내드릴게요."

    def _qa_product_scope(self, product: str, current_product_code: str) -> list[str]:
        if product in {"HUG", "SGI", "HF"}:
            return [product]
        if product == "COMPARE":
            return ["SGI", "HUG", "HF"]
        if current_product_code in {"HUG", "SGI", "HF"}:
            return [current_product_code]
        return ["SGI", "HUG", "HF"]

    def _qa_snippets_for_product(
        self,
        product_code: str,
        match: dict[str, Any],
        user_message: str,
        model_provider: str,
    ) -> list[dict[str, Any]]:
        plan = (match.get("matchDebug") or {}).get("plan") or {}
        candidates = self.qa_index.search_sources(product_code, user_message, match=match, plan=plan, limit=8, broad=False)
        selected = None
        if self._prefer_heuristic_source_selection(user_message, match):
            selected = self._fallback_source_snippet(user_message, match, candidates)
        if not selected:
            selected = self._select_source_snippet_with_react(user_message, match, candidates, model_provider)
        if not selected:
            selected = self._fallback_source_snippet(user_message, match, candidates)
        search_trace = {
            "productCode": product_code,
            "focusedCandidates": self._source_candidate_summaries(candidates),
            "broadCandidates": [],
            "selectedStepId": selected.get("stepId") if selected else None,
            "selectedFrom": "focused_search" if selected else None,
        }
        if not selected:
            broad_candidates = self.qa_index.search_sources(product_code, user_message, match=match, plan=plan, limit=8, broad=True)
            if self._prefer_heuristic_source_selection(user_message, match):
                selected = self._fallback_source_snippet(user_message, match, broad_candidates)
            if not selected:
                selected = self._select_source_snippet_with_react(user_message, match, broad_candidates, model_provider)
            if not selected:
                selected = self._fallback_source_snippet(user_message, match, broad_candidates)
            search_trace["broadCandidates"] = self._source_candidate_summaries(broad_candidates)
            search_trace["selectedStepId"] = selected.get("stepId") if selected else None
            search_trace["selectedFrom"] = "broad_scan" if selected else None
        if selected:
            selected["retrievalTrace"] = search_trace
        return [selected] if selected else []

    def _prefer_heuristic_source_selection(self, user_message: str, match: dict[str, Any]) -> bool:
        tokens = self._qa_tokens(" ".join([user_message, str(match.get("user_question") or "")]))
        return bool(tokens & {"kb시세", "시세", "신축", "빌라", "현장조사", "오피스텔", "주거용오피스텔", "주택유형"})

    def _fallback_source_snippet(
        self,
        user_message: str,
        match: dict[str, Any],
        candidates: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        if not candidates:
            return None
        query_tokens = self._qa_tokens(" ".join([user_message, str(match.get("user_question") or "")]))
        ranked: list[tuple[float, dict[str, Any]]] = []
        for candidate in candidates:
            product_code = str(candidate.get("productCode") or "")
            section = str(candidate.get("section") or "")
            text = str(candidate.get("text") or "")
            tokens = self._qa_tokens(text)
            score = float(candidate.get("score") or 0)
            if query_tokens & {"오피스텔", "주거용오피스텔", "주택유형"}:
                if section == "HOUSING":
                    score += 1.2
                if tokens & {"오피스텔", "주거용", "주거용오피스텔"}:
                    score += 2.2
                if tokens & {"아파트", "연립", "다세대", "주택유형", "등기사항증명서"}:
                    score += 0.7
                if tokens & {"다른", "맞춤형", "금융비용부담률", "투기", "규제지역"}:
                    score -= 1.6
                if "다른 전세대출" in text or "다른 맞춤형" in text:
                    score -= 1.2
            if query_tokens & {"kb시세", "시세", "신축", "빌라"}:
                if product_code == "SGI" and tokens & {"공시", "공동주택가격", "연립", "다세대"}:
                    score += 3.0
                if product_code == "HF" and tokens & {"현장조사", "공부", "개별등기"}:
                    score += 2.8
                if product_code == "HUG" and tokens & {"전세권리보험", "권리관계", "영업점", "공시가격"}:
                    score += 2.2
                if "시세조회 결과를 확인" in text:
                    score -= 2.0
                if "시세 조회를 통해 대출 가능여부 확인" in text and not (
                    tokens & {"공시", "현장조사", "공부", "전세권리보험"}
                ):
                    score -= 3.0
                if "kb시세조회" in text.lower() and "없" in user_message and not (
                    tokens & {"공시", "현장조사", "공부", "전세권리보험"}
                ):
                    score -= 2.0
                if "다음은" in text:
                    score -= 0.8
            if query_tokens & {"잔금", "2주", "10영업일", "심사"}:
                if tokens & {"2주", "10영업일", "심사", "자금"}:
                    score += 2.5
                if tokens & {"상환", "연체", "투기"} and not (tokens & {"2주", "10영업일"}):
                    score -= 1.5
            if query_tokens & {"계좌", "통장", "입금", "임대인"}:
                if tokens & {"계좌", "입금", "임대인"}:
                    score += 2.5
            ranked.append((score, candidate))
        ranked.sort(key=lambda item: item[0], reverse=True)
        selected_score, selected = ranked[0]
        return selected if selected_score > 0.35 else None

    def _source_candidate_summaries(self, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "productCode": item.get("productCode"),
                "stepId": item.get("stepId"),
                "section": item.get("section"),
                "score": item.get("score"),
                "sourceSearch": item.get("sourceSearch"),
                "overlap": item.get("overlap", []),
                "text": item.get("text"),
            }
            for item in candidates[:8]
        ]

    def _qa_snippet_candidates_for_product(
        self,
        product_code: str,
        match: dict[str, Any],
        user_message: str,
        *,
        broad: bool,
    ) -> list[dict[str, Any]]:
        product = self.kb.get_product(product_code)
        sections = [] if broad else self._qa_sections_for_match(match, user_message)
        intent = str(match.get("intent") or "")
        question = str(match.get("user_question") or "")
        debug = match.get("matchDebug") or {}
        retrieval_terms = " ".join(str(term) for term in debug.get("retrievalTerms") or [])
        query_tokens = self._qa_tokens(" ".join([str(match.get("category") or ""), intent, question, user_message, retrieval_terms]))
        scored: list[tuple[float, dict[str, Any]]] = []
        for step in product.get("flow", {}).get("steps", []):
            if sections and step.get("section") not in sections:
                continue
            bot_message = str(step.get("botMessage") or "")
            if not bot_message:
                continue
            step_tokens = self._qa_tokens(
                " ".join(
                    [
                        str(step.get("section") or ""),
                        str(step.get("stepName") or ""),
                        bot_message,
                    ]
                )
            )
            overlap = query_tokens & step_tokens
            if not overlap:
                continue
            section_bonus = self._qa_section_bonus(step.get("section"), sections)
            score = (len(overlap) / max(len(query_tokens), 1)) + (len(overlap) / max(len(step_tokens), 1) * 0.45) + section_bonus
            score += self._qa_topic_bonus(query_tokens, step_tokens, bot_message)
            score -= self._qa_topic_penalty(query_tokens, bot_message)
            if score <= 0.28:
                continue
            snippet_text = self._qa_relevant_message(bot_message, query_tokens)
            scored.append(
                (
                    score,
                    {
                        "productCode": product_code,
                        "section": step.get("section"),
                        "stepId": step.get("stepId"),
                        "stepType": step.get("type"),
                        "score": round(score, 4),
                        "sourceSearch": "broad_scan" if broad else "focused_search",
                        "text": self._qa_trim_message(snippet_text),
                    },
                )
            )
        scored.sort(key=lambda item: item[0], reverse=True)
        return [item for _, item in scored[:8]]

    def _select_source_snippet_with_react(
        self,
        user_message: str,
        match: dict[str, Any],
        candidates: list[dict[str, Any]],
        model_provider: str,
    ) -> dict[str, Any] | None:
        if not candidates:
            return None
        provider = (model_provider or "mock").strip().lower()
        if provider == "mock":
            return candidates[0]
        selected_step_id = self._llm_select_source_snippet(user_message, match, candidates, provider)
        if selected_step_id:
            return next((item for item in candidates if item.get("stepId") == selected_step_id), None)
        return None

    def _llm_select_source_snippet(
        self,
        user_message: str,
        match: dict[str, Any],
        candidates: list[dict[str, Any]],
        provider: str,
    ) -> str | None:
        system_prompt = (
            "너는 전세대출 combined JSON source verifier다. "
            "후보 문구 중 사용자 질문에 직접 답하는 원본 근거 stepId 하나를 고른다. "
            "질문과 직접 관련 없는 일반 조건, 다른 주제, 후속 선택 질문이면 reject한다. "
            "부합 후보가 없으면 selected_step_id를 null로 둔다. JSON 객체 하나만 출력한다."
        )
        prompt = json.dumps(
            {
                "task": "Select a source snippet that directly supports answering the Q&A interlude.",
                "user_message": user_message,
                "matched_qa": {
                    "id": match.get("id"),
                    "product": match.get("product"),
                    "category": match.get("category"),
                    "intent": match.get("intent"),
                    "user_question": match.get("user_question"),
                },
                "candidates": [
                    {
                        "productCode": item.get("productCode"),
                        "stepId": item.get("stepId"),
                        "section": item.get("section"),
                        "score": item.get("score"),
                        "text": item.get("text"),
                    }
                    for item in candidates[:8]
                ],
                "output_schema": {"selected_step_id": "stepId or null", "reason": "brief reason"},
            },
            ensure_ascii=False,
        )
        try:
            client = build_llm_client(provider)
            raw = self._complete_qa_with_timeout(provider, client, system_prompt, prompt)
            parsed = self._parse_json_object(raw)
            selected = parsed.get("selected_step_id")
            return str(selected) if selected else None
        except Exception:
            return None

    def _qa_sections_for_match(self, match: dict[str, Any], user_message: str) -> list[str]:
        intent = str(match.get("intent") or "")
        if intent in QA_INTENT_SECTIONS:
            return QA_INTENT_SECTIONS[intent]
        tokens = self._qa_tokens(" ".join([str(match.get("user_question") or ""), user_message]))
        if tokens & {"투기", "투기과열", "3억", "초과"}:
            return ["CUSTOMER", "APPLY"]
        if tokens & {"잔금", "2주", "10영업일", "심사", "계좌", "임대인"}:
            return ["APPLY"]
        if tokens & {"kb시세", "시세", "신축", "빌라", "현장조사", "오피스텔"}:
            return ["HOUSING", "CUSTOMER"]
        return QA_CATEGORY_SECTIONS.get(str(match.get("category") or ""), [])

    def _qa_section_bonus(self, section: str | None, sections: list[str]) -> float:
        if not sections or section not in sections:
            return 0.0
        return max(0.05, 0.24 - (sections.index(section) * 0.05))

    def _qa_topic_bonus(self, query_tokens: set[str], step_tokens: set[str], bot_message: str) -> float:
        bonus = 0.0
        if query_tokens & {"잔금", "2주", "10영업일", "심사", "시기"} and step_tokens & {"잔금", "2주", "10영업일", "자금", "심사"}:
            bonus += 0.35
        if query_tokens & {"계좌", "통장", "임대인"} and step_tokens & {"계좌", "임대인", "입금"}:
            bonus += 0.35
        if query_tokens & {"kb시세", "시세", "신축", "빌라"} and step_tokens & {"kb시세", "시세", "현장조사", "빌라", "연립"}:
            bonus += 0.35
        if query_tokens & {"오피스텔", "주거용오피스텔"} and step_tokens & {"오피스텔", "주거용", "시세", "주택"}:
            bonus += 0.55
        if query_tokens & {"투기", "투기과열", "3억", "초과"} and step_tokens & {"투기", "투기과열", "3억", "초과", "불가능"}:
            bonus += 0.55
        if query_tokens & {"투기", "투기과열", "3억", "초과"} and "신청이 불가능" in bot_message:
            bonus += 0.35
        if "apiCall" in bot_message or "API" in bot_message:
            bonus += 0.04
        if query_tokens & {"kb시세", "시세", "신축", "빌라"} and step_tokens & {"현장조사", "개별등기", "전세권리보험", "영업점", "공부"}:
            bonus += 0.32
        return bonus

    def _qa_topic_penalty(self, query_tokens: set[str], bot_message: str) -> float:
        penalty = 0.0
        generic_customer_question = "부부합산 주택보유수" in bot_message or "주택 수가 무주택이거나 1주택" in bot_message
        if generic_customer_question and query_tokens & {"잔금", "2주", "10영업일", "심사", "계좌", "임대인", "kb시세", "시세", "신축", "빌라", "오피스텔"}:
            penalty += 0.55
        if "적격심사" in bot_message and query_tokens & {"투기", "투기과열", "3억", "초과"}:
            penalty += 0.45
        if "상환 의무" in bot_message and query_tokens & {"투기", "투기과열", "3억", "초과"}:
            penalty += 0.25
        if "선택해주세요" in bot_message and query_tokens & {"잔금", "계좌", "통장", "kb시세", "시세", "오피스텔"}:
            penalty += 0.2
        if ("다른 전세대출" in bot_message or "다른 맞춤형" in bot_message) and query_tokens & {"오피스텔", "주택유형", "가능상품"}:
            penalty += 0.55
        if "시세조회 결과를 확인" in bot_message and query_tokens & {"신축", "없으면", "kb시세", "빌라"}:
            penalty += 0.45
        return penalty

    def _qa_relevant_message(self, message: str, query_tokens: set[str]) -> str:
        compact = re.sub(r"\s+", " ", message).strip()
        parts = [part.strip() for part in re.split(r"(?<=[.!?。])\s+| - ", compact) if part.strip()]
        if not parts:
            return compact
        scored = []
        for part in parts:
            tokens = self._qa_tokens(part)
            overlap = tokens & query_tokens
            score = len(overlap)
            score += 3 if query_tokens & {"계좌", "통장", "임대인"} and tokens & {"계좌", "입금", "임대인"} else 0
            score += 3 if query_tokens & {"잔금", "2주", "10영업일", "심사"} and tokens & {"잔금", "2주", "10영업일", "심사", "자금"} else 0
            score += 3 if query_tokens & {"kb시세", "시세", "신축", "빌라"} and tokens & {"시세", "현장조사", "개별등기", "전세권리보험", "영업점", "공부"} else 0
            score += 3 if query_tokens & {"오피스텔", "주거용오피스텔"} and tokens & {"오피스텔", "주거용", "시세", "주택"} else 0
            score += 4 if query_tokens & {"투기", "투기과열", "3억", "초과"} and tokens & {"투기", "투기과열", "3억", "초과", "불가능"} else 0
            if score > 0:
                scored.append((score, part))
        if not scored:
            return compact
        scored.sort(key=lambda item: item[0], reverse=True)
        selected = [part for _, part in scored[:2]]
        return " ".join(selected)

    def _qa_trim_message(self, message: str) -> str:
        compact = re.sub(r"\s+", " ", message).strip()
        if len(compact) <= 230:
            return compact
        return compact[:227].rstrip() + "..."

    def _is_api_input_step(self, step: dict[str, Any] | None) -> bool:
        # 선택지 없이 자유 입력(물건 정보 등)을 받는 api 스텝인지 여부.
        if not step or step.get("type") != "api" or not step.get("nextStepId"):
            return False
        return not (step.get("userAction") or {}).get("options")

    def _reply_api_input_step(
        self, session: ChatSession, message: str, step: dict[str, Any]
    ) -> dict[str, Any]:
        # api 입력 스텝은 사용자가 동/호수 등 숫자를 입력해도 옵션 번호로 오인하지 않도록
        # NLU 옵션 해석을 건너뛰고, 입력 원문을 물건 정보로 저장한 뒤 다음 스텝으로 진행한다.
        # (추후 실제 시세조회 API 연동 시 property_query 값을 그대로 사용할 수 있다.)
        session.history.append(ChatTurn(role="user", content=message))
        self._merge_slots(session, {"property_query": message})
        # 스텝의 apiCall은 다음 api_result 스텝에서 결과를 보여주도록 pending으로 넘긴다.
        self._set_pending_api_call(session, step.get("apiCall"))
        product = self.kb.get_product(session.product_code)
        final_step_id, auto_skipped_steps = self._advance_known_steps(
            product, step["nextStepId"], session
        )
        session.current_step_id = final_step_id
        return self._emit_current_step(
            session,
            decision={
                "phase": "api_input",
                "previousStepId": step.get("stepId"),
                "capturedInput": message,
                "matchedNextStepId": step["nextStepId"],
                "autoSkippedSteps": auto_skipped_steps,
                "slotStore": session.slots,
            },
        )

    def _defers_api_result(self, step: dict[str, Any], api_call: dict[str, Any]) -> bool:
        # 입력을 먼저 받는 api 스텝(type=api, 뒤에 api_result 스텝으로 연결)이면서
        # 고정 시세/공시가격 결과가 있는 경우에만, 결과 노출을 다음 스텝으로 미룬다.
        if step.get("type") != "api" or not step.get("nextStepId"):
            return False
        return str(api_call.get("name", "")) in TEST_API_RESULTS

    def _apply_api_result(self, payload: dict[str, Any], api_call: dict[str, Any]) -> None:
        api_name = str(api_call.get("name", ""))
        api_result = TEST_API_RESULTS.get(api_name)
        metadata = payload.setdefault("metadata", {})
        metadata["apiCall"] = api_call
        if api_result:
            content = api_result["content"]
            if content not in payload["message"]:
                payload["message"] = f"{content}\n\n{payload['message']}"
            metadata["apiResultSource"] = api_result["sourcePath"]
        else:
            metadata["apiResultSource"] = "original-json:apiCall-without-test-result"

        for event in metadata.get("trace", []):
            if event.get("stage") == "FINAL_ANSWER":
                event.setdefault("data", {})["message"] = payload["message"]
                event["data"]["apiCall"] = api_call
                event["data"]["apiResultSource"] = metadata["apiResultSource"]
        metadata.setdefault("trace", []).insert(
            -1 if metadata.get("trace") else 0,
            {
                "stage": "API_CALL",
                "summary": "원본 JSON의 apiCall 또는 SystemPrompt 테스트용 API 결과를 현재 step에 반영",
                "data": {
                    "apiCall": api_call,
                    "apiResultSource": metadata["apiResultSource"],
                    "hasFixedTestResult": bool(api_result),
                },
            },
        )

    def _is_integrated_virtual_step(self, step_id: str | None) -> bool:
        return step_id in {
            INTEGRATED_COMMON_CONDITION_STEP_ID,
            INTEGRATED_EMPLOYMENT_STEP_ID,
            INTEGRATED_CO_TENANT_STEP_ID,
            INTEGRATED_HOME_OWNERSHIP_STEP_ID,
            INTEGRATED_REGULATED_AREA_STEP_ID,
            INTEGRATED_HOUSING_TYPE_STEP_ID,
            INTEGRATED_PRODUCT_SELECT_STEP_ID,
            INTEGRATED_INELIGIBLE_STEP_ID,
        }

    def _reply_integrated_virtual_step(self, session: ChatSession, message: str) -> dict[str, Any]:
        step_id = session.current_step_id or ""
        if step_id == INTEGRATED_INELIGIBLE_STEP_ID:
            return self.start(session, message)

        analysis = self.nlu.analyze(
            message,
            session.model_provider,
            current_step=self._integrated_step_for_nlu(step_id),
            known_slots=session.slots,
            allow_deterministic=False,
        )
        # 사용자가 "3"처럼 명시적으로 번호를 고른 경우, LLM NLU가 다른 번호로 오분류하더라도
        # 정확한 숫자 선택을 우선한다. (예: 상품 선택 메뉴에서 "3"을 골랐는데 NLU가 1로 잘못 판단해
        # 엉뚱한 상품으로 라우팅되던 문제 방지)
        option_index = self._integrated_exact_option_index(step_id, message) or self._validated_integrated_option_index(step_id, analysis)
        self._merge_slots(session, self._validated_nlu_slots(analysis.slots, message))
        self._merge_slots(session, self._slots_from_integrated_answer(step_id, option_index))
        session.history.append(
            ChatTurn(
                role="user",
                content=message,
                metadata={
                    "integratedRoute": {
                        "previousStepId": step_id,
                        "source": "SystemPrompt.txt + fewshot_jeonsae_loan.json",
                        "nlu": self._analysis_metadata(analysis),
                    }
                },
            )
        )

        if step_id == INTEGRATED_PRODUCT_SELECT_STEP_ID:
            return self._route_integrated_product_selection(session, message, option_index=option_index)

        if step_id == INTEGRATED_HOME_OWNERSHIP_STEP_ID and session.slots.get("home_ownership") == "2주택":
            session.current_step_id = INTEGRATED_INELIGIBLE_STEP_ID
            session.is_terminal = True
            return self._emit_integrated_ineligible(
                session,
                decision={
                    "phase": "integrated_ineligible",
                    "previousStepId": step_id,
                    "resolverMessage": message,
                    "slotStore": session.slots,
                    "source": "HUG/SGI/HF combined CUSTOMER 주택보유수 공통 terminal 문구",
                },
            )
        if step_id == INTEGRATED_REGULATED_AREA_STEP_ID and session.slots.get("regulated_area_current") is True:
            session.current_step_id = INTEGRATED_INELIGIBLE_STEP_ID
            session.is_terminal = True
            return self._emit_integrated_ineligible(
                session,
                decision={
                    "phase": "integrated_ineligible",
                    "previousStepId": step_id,
                    "resolverMessage": message,
                    "slotStore": session.slots,
                    "source": "HUG/SGI/HF combined CUSTOMER 규제지역 terminal 문구",
                },
            )

        next_step_id = self._next_integrated_step(session.slots, after_step_id=step_id)
        session.current_step_id = next_step_id
        return self._emit_integrated_virtual_step(
            session,
            decision={
                "phase": "integrated_virtual_reply",
                "previousStepId": step_id,
                "resolverMessage": message,
                "matchedNextStepId": next_step_id,
                "source": "SystemPrompt.txt section 5, fewshot operatingRules",
                "slotStore": session.slots,
            },
        )

    def _integrated_ineligible_by_slots(self, slots: dict[str, Any]) -> bool:
        # 이미 확정된 부적합 조건: 2주택 보유, 또는 보유주택이 현재도 규제지역.
        home = slots.get("home_ownership")
        if home == "2주택":
            return True
        # regulated_area_current 는 '보유 주택'이 현재 규제지역인지를 뜻하므로 True 이면
        # 주택 보유를 함의한다. 명시적으로 무주택인 경우만 제외하고 부적합으로 본다.
        if slots.get("regulated_area_current") is True and home != "무주택":
            return True
        return False

    def _next_integrated_step(self, slots: dict[str, Any], after_step_id: str | None = None) -> str:
        # 부적합이 이미 확정되면 남은 조건 질문을 건너뛰고 바로 부적합 터미널로 안내한다.
        if self._integrated_ineligible_by_slots(slots):
            return INTEGRATED_INELIGIBLE_STEP_ID
        order = [
            INTEGRATED_COMMON_CONDITION_STEP_ID,
            INTEGRATED_EMPLOYMENT_STEP_ID,
            INTEGRATED_CO_TENANT_STEP_ID,
            INTEGRATED_HOME_OWNERSHIP_STEP_ID,
            INTEGRATED_REGULATED_AREA_STEP_ID,
            INTEGRATED_HOUSING_TYPE_STEP_ID,
            INTEGRATED_PRODUCT_SELECT_STEP_ID,
        ]
        start_index = 0
        if after_step_id in order:
            start_index = order.index(after_step_id) + 1

        for step_id in order[start_index:]:
            if step_id == INTEGRATED_COMMON_CONDITION_STEP_ID and not self._has_contract_slots(slots):
                return step_id
            if step_id == INTEGRATED_EMPLOYMENT_STEP_ID and (
                not slots.get("employment_type")
                or (
                    slots.get("employment_type") == "business_owner"
                    and "income_certificate_scraping_available" not in slots
                )
            ):
                # 개인사업자는 소득금액증명원 스크래핑 가능 여부까지 확인해야 하므로 건너뛰지 않는다.
                return step_id
            if step_id == INTEGRATED_CO_TENANT_STEP_ID and "co_tenant" not in slots:
                return step_id
            if step_id == INTEGRATED_HOME_OWNERSHIP_STEP_ID and not slots.get("home_ownership"):
                return step_id
            if step_id == INTEGRATED_REGULATED_AREA_STEP_ID:
                if slots.get("home_ownership") == "2주택":
                    return INTEGRATED_INELIGIBLE_STEP_ID
                if slots.get("home_ownership") == "1주택":
                    if slots.get("regulated_area_current") is True:
                        return INTEGRATED_INELIGIBLE_STEP_ID
                    if "regulated_area_current" not in slots:
                        return step_id
                continue
            if step_id == INTEGRATED_HOUSING_TYPE_STEP_ID and not slots.get("housing_type"):
                return step_id
            if step_id == INTEGRATED_PRODUCT_SELECT_STEP_ID:
                return step_id
        return INTEGRATED_PRODUCT_SELECT_STEP_ID

    def _has_contract_slots(self, slots: dict[str, Any]) -> bool:
        return bool(slots.get("contract_status")) and "paid_deposit_5_percent" in slots

    def _route_integrated_product_selection(
        self,
        session: ChatSession,
        message: str,
        *,
        option_index: int | None = None,
    ) -> dict[str, Any]:
        virtual = INTEGRATED_VIRTUAL_STEPS[INTEGRATED_PRODUCT_SELECT_STEP_ID]
        normalized = message.strip().lower()
        for idx, option in enumerate(virtual["options"], start=1):
            if option_index == idx or self._matches_option(normalized, option["label"], idx):
                product_code = option["productCode"]
                session.product_code = product_code
                session.current_step_id = option.get("targetEntryStepId") or "PRODUCT01"
                relation_flow = self._relation_flow_for_entry(product_code, "PRODUCT")
                session.flow_state = {
                    "entrySection": "PRODUCT",
                    "sectionOrder": (relation_flow or {}).get("sectionOrder") or [],
                    "redirectMessage": None,
                    "redirectShown": False,
                }
                return self._emit_current_step(
                    session,
                    decision={
                        "phase": "integrated_product_route",
                        "previousStepId": INTEGRATED_PRODUCT_SELECT_STEP_ID,
                        "resolverMessage": message,
                        "targetProduct": product_code,
                        "nextStepId": session.current_step_id,
                        "source": "SystemPrompt.txt section 5 상품 선택 질문",
                        "slotStore": session.slots,
                    },
                )
        return self._emit_integrated_virtual_step(
            session,
            decision={
                "phase": "integrated_product_select_retry",
                "previousStepId": INTEGRATED_PRODUCT_SELECT_STEP_ID,
                "resolverMessage": message,
                "source": "SystemPrompt.txt section 6 선택지 처리",
                "slotStore": session.slots,
            },
            prefix="선택하신 내용을 정확히 확인하기 어렵습니다. 원하시는 항목을 번호로 선택해주세요.",
        )

    def _repeat_integrated_common_condition(self, session: ChatSession, message: str) -> dict[str, Any]:
        session.history.append(
            ChatTurn(
                role="user",
                content=message,
                metadata={
                    "integratedRoute": {
                        "sourceFewshotId": "FS04",
                        "note": "후속 통합 추천 step은 원본 combined JSON에 구조화되어 있지 않아 FS04 공통 조건 카드를 유지",
                    }
                },
            )
        )
        return self._emit_integrated_common_condition(
            session,
            decision={
                "phase": "integrated_common_condition_repeat",
                "previousStepId": INTEGRATED_COMMON_CONDITION_STEP_ID,
                "resolverMessage": message,
                "sourceFewshotId": "FS04",
                "slotStore": session.slots,
            },
        )

    def _emit_integrated_common_condition(
        self,
        session: ChatSession,
        analysis=None,
        decision: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        content = self._fewshot_assistant_content("FS04")
        message, options = self._split_numbered_options(content)
        payload = self._integrated_payload(
            session=session,
            step_id=INTEGRATED_COMMON_CONDITION_STEP_ID,
            section="CUSTOMER",
            step_type="question",
            content=content,
            message_without_options=message,
            options=options,
            answer_source="fewshot:FS04",
            source_path="fewshots[id=FS04].turns[-1].content",
            analysis=analysis,
            decision=decision,
        )
        session.history.append(ChatTurn(role="assistant", content=payload["message"], metadata=payload["metadata"]))
        return payload

    def _emit_integrated_virtual_step(
        self,
        session: ChatSession,
        decision: dict[str, Any] | None = None,
        prefix: str | None = None,
    ) -> dict[str, Any]:
        # 다음 step이 부적합 터미널로 결정되면 가상 step 렌더 대신 부적합 안내를 emit한다.
        # (모든 호출부에서 INELIGIBLE 반환을 안전하게 처리하기 위한 공통 가드)
        if session.current_step_id == INTEGRATED_INELIGIBLE_STEP_ID:
            session.is_terminal = True
            return self._emit_integrated_ineligible(session, decision=decision)
        payload = self._build_integrated_virtual_payload(session, decision=decision, prefix=prefix)
        session.history.append(ChatTurn(role="assistant", content=payload["message"], metadata=payload["metadata"]))
        return payload

    def _build_integrated_virtual_payload(
        self,
        session: ChatSession,
        decision: dict[str, Any] | None = None,
        prefix: str | None = None,
    ) -> dict[str, Any]:
        step_id = session.current_step_id or INTEGRATED_COMMON_CONDITION_STEP_ID
        if step_id == INTEGRATED_COMMON_CONDITION_STEP_ID:
            content = self._fewshot_assistant_content("FS04")
            message, options = self._split_numbered_options(content)
            if prefix:
                content = f"{prefix}\n\n{content}"
            return self._integrated_payload(
                session=session,
                step_id=INTEGRATED_COMMON_CONDITION_STEP_ID,
                section="CUSTOMER",
                step_type="question",
                content=content,
                message_without_options=message,
                options=options,
                answer_source="fewshot:FS04",
                source_path="fewshots[id=FS04].turns[-1].content",
                analysis=None,
                decision=decision,
            )
        virtual = INTEGRATED_VIRTUAL_STEPS[step_id]
        options = [{"label": option["label"]} for option in virtual["options"]]
        numbered = "\n".join(f"{idx}. {option['label']}" for idx, option in enumerate(options, start=1))
        message = virtual["message"]
        if step_id == INTEGRATED_PRODUCT_SELECT_STEP_ID:
            message = self._integrated_product_selection_message(session)
        elif (
            step_id == INTEGRATED_EMPLOYMENT_STEP_ID
            and session.slots.get("employment_type") == "business_owner"
            and "income_certificate_scraping_available" not in session.slots
        ):
            # 이미 개인사업자로 확인된 경우, 소득금액증명원 스크래핑 가능 여부만 확인한다.
            message = "개인사업자로 확인했어요. 소득금액증명원 스크래핑이 가능하시면 2번을, 어려우시면 3번을 선택해 주세요."
        content = f"{message}\n\n{numbered}"
        if prefix:
            content = f"{prefix}\n\n{content}"
        payload = self._integrated_payload(
            session=session,
            step_id=step_id,
            section=virtual["section"],
            step_type=virtual["type"],
            content=content,
            message_without_options=message,
            options=options,
            answer_source=virtual["answerSource"],
            source_path=virtual["sourcePath"],
            analysis=None,
            decision=decision,
        )
        return payload

    def _emit_integrated_ineligible(
        self,
        session: ChatSession,
        decision: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        # 부적합 사유에 맞는 안내 문구를 선택한다.
        if (
            session.slots.get("regulated_area_current") is True
            and session.slots.get("home_ownership") != "무주택"
            and session.slots.get("home_ownership") != "2주택"
        ):
            message = "대출신청일 현재도 투기/투기과열지구 소재 3억원 초과인 경우 신청이 불가능합니다. 다른 전세대출로 안내해드릴까요?"
            answer_source = "combined-json:regulated-area-terminal"
            source_path = "SGI/HUG/HF combined CUSTOMER 규제지역 terminal botMessage"
        else:
            message = "세대주와 세대원을 포함한 부부의 주택 수가 무주택이거나 1주택 이하여야 대출 신청이 가능합니다. 다주택자(2주택 이상)는 대출이 불가능합니다. 다른 전세대출로 안내해드릴까요?"
            answer_source = "combined-json:common-home-ownership-terminal"
            source_path = "HUG/SGI/HF combined CUSTOMER 주택보유수 terminal botMessage"
        payload = self._integrated_payload(
            session=session,
            step_id=INTEGRATED_INELIGIBLE_STEP_ID,
            section="CUSTOMER",
            step_type="terminal",
            content=message,
            message_without_options=message,
            options=[],
            answer_source=answer_source,
            source_path=source_path,
            analysis=None,
            decision=decision,
            is_terminal=True,
        )
        reminder = self._assumed_items_reminder(session)
        if reminder:
            payload["message"] = f"{payload['message']}\n\n{reminder}"
            payload["metadata"]["assumedItems"] = session.slots.get("__assumed_items__")
        session.history.append(ChatTurn(role="assistant", content=payload["message"], metadata=payload["metadata"]))
        return payload

    def _integrated_option_index(self, step_id: str, message: str) -> int | None:
        if step_id == INTEGRATED_COMMON_CONDITION_STEP_ID:
            options = self._split_numbered_options(self._fewshot_assistant_content("FS04"))[1]
        else:
            virtual = INTEGRATED_VIRTUAL_STEPS.get(step_id)
            options = [{"label": option["label"]} for option in virtual.get("options", [])] if virtual else []
        normalized = message.strip().lower()
        for idx, option in enumerate(options, start=1):
            if self._matches_option(normalized, str(option.get("label", "")), idx):
                return idx
        policy_index = self._policy_option_index(step_id, message)
        if policy_index:
            return policy_index
        return None

    def _integrated_exact_option_index(self, step_id: str, message: str) -> int | None:
        normalized = message.strip().lower()
        if not re.fullmatch(r"\d+\s*번?", normalized):
            return None
        return self._integrated_option_index(step_id, message)

    def _validated_integrated_option_index(self, step_id: str, analysis) -> int | None:
        option_index = analysis.option_index
        if step_id != INTEGRATED_PRODUCT_SELECT_STEP_ID:
            return option_index
        virtual = INTEGRATED_VIRTUAL_STEPS.get(step_id)
        if not virtual:
            return option_index
        options = virtual.get("options") or []
        product_hint = str(getattr(analysis, "product_hint", "") or "").upper()
        hinted_index = None
        if product_hint:
            for idx, option in enumerate(options, start=1):
                if str(option.get("productCode") or "").upper() == product_hint:
                    hinted_index = idx
                    break
        if option_index and 1 <= option_index <= len(options):
            selected_product = str(options[option_index - 1].get("productCode") or "").upper()
            if hinted_index and selected_product and selected_product != product_hint:
                return hinted_index
            return option_index
        return None

    def _policy_option_index(self, step_id: str, message: str) -> int | None:
        normalized = message.strip().lower()
        for item in self.policy.slot_filling.get("fewshots", []):
            if item.get("current_step") != step_id:
                continue
            example = str(item.get("user") or "").lower()
            output = item.get("output") or {}
            option_index = output.get("option_index")
            if not option_index:
                continue
            overlap = self._qa_tokens(example) & self._qa_tokens(normalized)
            if len(overlap) >= 2 or example in normalized or normalized in example:
                return int(option_index)
        return None

    def _slots_from_integrated_answer(self, step_id: str, option_index: int | None) -> dict[str, Any]:
        if option_index is None:
            return {}
        if step_id == INTEGRATED_COMMON_CONDITION_STEP_ID:
            if option_index == 1:
                return {"contract_status": "contracted", "paid_deposit_5_percent": True}
            if option_index == 2:
                return {"contract_status": "not_confirmed_continue", "paid_deposit_5_percent": False}
            if option_index == 3:
                return {"contract_status": "will_restart_after_contract", "paid_deposit_5_percent": False}
        if step_id == INTEGRATED_EMPLOYMENT_STEP_ID:
            if option_index == 1:
                return {"employment_type": "employee", "employment_period": "1년 이상 재직"}
            if option_index == 2:
                return {"employment_type": "business_owner", "income_certificate_scraping_available": True}
            if option_index == 3:
                return {"employment_type": "none", "income_certificate_scraping_available": False}
        if step_id == INTEGRATED_CO_TENANT_STEP_ID:
            return {1: {"co_tenant": False}, 2: {"co_tenant": True}}.get(option_index, {})
        if step_id == INTEGRATED_HOME_OWNERSHIP_STEP_ID:
            return {1: {"home_ownership": "무주택"}, 2: {"home_ownership": "1주택"}, 3: {"home_ownership": "2주택"}}.get(option_index, {})
        if step_id == INTEGRATED_REGULATED_AREA_STEP_ID:
            return {1: {"regulated_area_current": False}, 2: {"regulated_area_current": True}}.get(option_index, {})
        if step_id == INTEGRATED_HOUSING_TYPE_STEP_ID:
            # 주택유형 선택만으로 시세조회를 자동 실행하지 않는다. 시세조회는 명시 요청 시에만.
            return {
                1: {"housing_type": "아파트"},
                2: {"housing_type": "연립, 다세대"},
                3: {"housing_type": "기타 주택"},
            }.get(option_index, {})
        return {}

    def _integrated_relevant_slots(self, step_id: str, slots: dict[str, Any]) -> dict[str, Any]:
        relevant_by_step = {
            INTEGRATED_COMMON_CONDITION_STEP_ID: {"contract_status", "paid_deposit_5_percent"},
            INTEGRATED_EMPLOYMENT_STEP_ID: {"employment_type", "employment_period", "income_certificate_scraping_available"},
            INTEGRATED_CO_TENANT_STEP_ID: {"co_tenant"},
            INTEGRATED_HOME_OWNERSHIP_STEP_ID: {"home_ownership"},
            INTEGRATED_REGULATED_AREA_STEP_ID: {"regulated_area_current"},
            INTEGRATED_HOUSING_TYPE_STEP_ID: {"housing_type", "property_api"},
            INTEGRATED_PRODUCT_SELECT_STEP_ID: set(),
        }
        allowed = relevant_by_step.get(step_id, set())
        return {key: value for key, value in (slots or {}).items() if key in allowed}

    def _slots_from_step_answer(self, step: dict[str, Any], message: str) -> dict[str, Any]:
        option_index, option_label = self._matched_step_option(step, message)
        if not option_label:
            return {}

        slots: dict[str, Any] = {}
        bot_message = str(step.get("botMessage") or "")
        label = option_label.strip()

        if "임대차계약" in bot_message and "5%" in bot_message:
            if option_index == 1:
                slots.update({"contract_status": "contracted", "paid_deposit_5_percent": True})
            elif option_index == 2:
                slots.update({"contract_status": "not_confirmed_continue", "paid_deposit_5_percent": False})
            elif option_index == 3:
                slots.update({"contract_status": "will_restart_after_contract", "paid_deposit_5_percent": False})

        if label in {"무주택자", "무주택"}:
            slots["home_ownership"] = "무주택"
        elif label in {"1주택자", "1주택"}:
            slots["home_ownership"] = "1주택"
        elif label in {"2주택자", "2주택"}:
            slots["home_ownership"] = "2주택"

        if "공동임차인" in label:
            slots["co_tenant"] = "아닙니다" not in label and "아니" not in label
        if "규제지역" in label:
            slots["regulated_area_current"] = not ("아니에요" in label or "아님" in label)
        if any(token in label for token in ("직장인", "재직")):
            slots["employment_type"] = "employee"
            slots["employment_period"] = label
        if "개인사업자" in label:
            slots["employment_type"] = "business_owner"
            if "소득금액증명원" in label or "스크래핑" in label:
                slots["income_certificate_scraping_available"] = True
        if "둘 다 해당하지" in label:
            slots["employment_type"] = "none"
            slots["income_certificate_scraping_available"] = False
        if "40% 이내" in label:
            slots["financial_burden_over_40"] = False
        if "40%를 초과" in label:
            slots["financial_burden_over_40"] = True
        if label in {"아파트", "연립, 다세대", "기타 주택"}:
            slots["housing_type"] = label
        if "신규계약" in label:
            slots["lease_contract_type"] = "신규계약"
        if "갱신계약" in label:
            slots["lease_contract_type"] = "갱신계약"
        if "등기부등본상 3개월 이상" in label:
            slots["hug_owner_condition"] = "owner_3_months"
        if "최초 수분양자" in label:
            slots["hug_owner_condition"] = "first_buyer"
        if "현직장 기준 1년 이상" in label:
            slots["hug_owner_condition"] = "tenant_employee_1_year"
        if "어느 하나도 해당하지" in label:
            slots["hug_owner_condition"] = "none"
        return slots

    def _matched_step_option(self, step: dict[str, Any], message: str) -> tuple[int | None, str | None]:
        action = step.get("userAction") or {}
        normalized = message.strip().lower()
        if action.get("type") == "confirm":
            label = str(action.get("label", "다음"))
            if self._matches_option(normalized, label, 1) or self._is_confirm(action, normalized):
                return 1, label
            return None, None
        for idx, option in enumerate(action.get("options") or [], start=1):
            label = str(option.get("label", ""))
            if self._matches_option(normalized, label, idx):
                return idx, label
        return None, None

    def _integrated_product_selection_message(self, session: ChatSession) -> str:
        home = session.slots.get("home_ownership")
        evaluations = rank_products(session.slots)
        lines = [
            "확인된 조건 기준으로 상품별 가능 여부를 원본 상담 데이터 범위 안에서 점검했습니다.",
        ]
        if home:
            lines.append(f"현재 확인된 주택보유 조건: {home}")
        if session.slots.get("paid_deposit_5_percent") is True:
            lines.append("임대차계약 체결 및 임차보증금 5% 이상 지급 조건은 충족한 것으로 기록했습니다.")
        elif session.slots.get("paid_deposit_5_percent") is False:
            lines.append("임대차계약 체결 또는 임차보증금 5% 지급은 아직 확정 조건으로 보지 않고 상담을 이어갑니다.")
        property_api = session.slots.get("property_api")
        if property_api in TEST_API_RESULTS:
            lines.extend(["", TEST_API_RESULTS[property_api]["content"]])

        lines.extend(
            [
                "",
                "한도 안내 기준으로는 서울보증보험(SGI)은 최대 5억원, 주택도시보증공사(HUG)는 최대 4.5억원, 주택금융공사(HF)는 최대 2.22억원으로 안내되어 있습니다.",
                "다만 실제 추천은 재직·소득 조건, 임대차계약 조건, 주택 유형, 보증 심사 가능 여부를 함께 확인해야 하므로 현재 단계에서는 신청 가능성을 확정하지 않습니다.",
                "",
                "**상품별 현재 판정** (신청 가능성이 높은 순):",
                "",
                "| 순위 | 상품 | 판정 | 사유 |",
                "| --- | --- | --- | --- |",
            ]
        )
        for rank, item in enumerate(evaluations, start=1):
            status_label = {
                "possible": "✅ 가능 후보",
                "needs_more_info": "🔎 추가확인 필요",
                "ineligible": "❌ 부적합",
            }.get(item["status"], item["status"])
            reason = item["reasons"][0] if item["reasons"] else "추가 확인이 필요합니다."
            limit_note = self._product_limit_note(item["productCode"], session.slots)
            if limit_note:
                reason = f"{limit_note} {reason}"
            # 표 셀 구분자/줄바꿈과 충돌하지 않도록 정리
            reason = reason.replace("|", "/").replace("\n", " ").strip()
            lines.append(f"| {rank} | {item['productCode']} | {status_label} | {reason} |")
        lines.extend(
            [
                "",
                "가능 후보가 있더라도 원본 상품 플로우의 남은 조건 확인을 이어가야 합니다.",
                "어떤 상품으로 신청을 진행하시겠어요?",
            ]
        )
        return "\n".join(lines)

    def _product_limit_note(self, product_code: str, slots: dict[str, Any]) -> str:
        lease_deposit = slots.get("lease_deposit")
        if not isinstance(lease_deposit, (int, float)) or lease_deposit <= 0:
            return ""
        limits = self.policy.product_recommendation.get("limits") or {
            "SGI": 500_000_000,
            "HUG": 450_000_000,
            "HF": 222_000_000,
        }
        limit = limits.get(product_code)
        if not limit:
            return ""
        deposit_eok = lease_deposit / 100_000_000
        limit_eok = limit / 100_000_000
        if product_code == "SGI" and lease_deposit <= limit:
            return f"전세보증금 {deposit_eok:g}억원 기준 최대한도 {limit_eok:g}억원으로 한도상 가장 근접합니다."
        if lease_deposit > limit:
            return f"전세보증금 {deposit_eok:g}억원 대비 최대한도 {limit_eok:g}억원이라 한도상 제한이 있을 수 있습니다."
        return ""

    def _integrated_payload(
        self,
        *,
        session: ChatSession,
        step_id: str,
        section: str,
        step_type: str,
        content: str,
        message_without_options: str,
        options: list[dict[str, Any]],
        answer_source: str,
        source_path: str,
        analysis=None,
        decision: dict[str, Any] | None = None,
        is_terminal: bool = False,
    ) -> dict[str, Any]:
        payload = {
            "sessionId": session.session_id,
            "productCode": session.product_code,
            "stepId": step_id,
            "section": section,
            "type": step_type,
            "message": content,
            "options": options,
            "isTerminal": is_terminal,
            "metadata": {
                "productCode": session.product_code,
                "modelProvider": session.model_provider,
                "nluSource": analysis.source if analysis else None,
                "nluConfidence": analysis.confidence if analysis else None,
                "nluError": analysis.error if analysis else None,
                "answerSource": answer_source,
                "answerError": None,
                "stepId": step_id,
                "section": section,
                "type": step_type,
                "slots": session.slots,
                "trace": self._integrated_trace_events(
                    session,
                    message_without_options,
                    options,
                    analysis,
                    decision,
                    step_id=step_id,
                    section=section,
                    answer_source=answer_source,
                    source_path=source_path,
                    is_terminal=is_terminal,
                ),
            },
        }
        return payload

    def _fewshot_assistant_content(self, fewshot_id: str) -> str:
        for item in self.kb.fewshot.get("fewshots", []):
            if item.get("id") != fewshot_id:
                continue
            for turn in reversed(item.get("turns", [])):
                if turn.get("role") == "assistant" and turn.get("content"):
                    return str(turn["content"])
        raise FlowError(f"Few-shot not found: {fewshot_id}")

    def _split_numbered_options(self, content: str) -> tuple[str, list[dict[str, Any]]]:
        lines = content.strip().splitlines()
        option_lines: list[str] = []
        while lines and self._numbered_option_label(lines[-1]) is not None:
            option_lines.insert(0, lines.pop())
        message = "\n".join(lines).strip()
        options = [{"label": self._numbered_option_label(line)} for line in option_lines]
        return message, options

    def _numbered_option_label(self, line: str) -> str | None:
        stripped = line.strip()
        if not stripped or "." not in stripped:
            return None
        number, label = stripped.split(".", 1)
        if number.strip().isdigit() and label.strip():
            return label.strip()
        return None

    def _step_payload(
        self,
        session: ChatSession,
        step: dict[str, Any],
        analysis=None,
        decision: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        action = step.get("userAction") or {}
        options = []
        if action.get("type") == "confirm":
            options.append({"label": action.get("label", "다음")})
        else:
            options = [{"label": option.get("label")} for option in action.get("options") or []]

        source_message = step.get("botMessage") or ""
        answer = self.answer_generator.generate(
            model_provider=session.model_provider,
            user_message=self._latest_user_message(session),
            base_bot_message=source_message,
            options=options,
            product_code=session.product_code,
            step=step,
            slots=session.slots,
        )
        message = answer.message

        trace = self._trace_events(session, step, source_message, message, options, analysis, decision, answer)
        return {
            "sessionId": session.session_id,
            "productCode": session.product_code,
            "stepId": step.get("stepId"),
            "section": step.get("section"),
            "type": step.get("type"),
            "message": message,
            "options": options,
            "isTerminal": session.is_terminal,
            "metadata": {
                "productCode": session.product_code,
                "modelProvider": session.model_provider,
                "nluSource": analysis.source if analysis else None,
                "nluConfidence": analysis.confidence if analysis else None,
                "nluError": analysis.error if analysis else None,
                "answerSource": answer.source,
                "answerError": answer.error,
                "stepId": step.get("stepId"),
                "section": step.get("section"),
                "type": step.get("type"),
                "slots": session.slots,
                "trace": trace,
            },
        }

    def serialize_session(self, session: ChatSession) -> dict[str, Any]:
        data = asdict(session)
        data["history"] = [asdict(turn) for turn in session.history]
        return data

    def _validated_nlu_slots(self, slots: dict[str, Any], user_message: str) -> dict[str, Any]:
        filtered = dict(slots or {})
        msg_lower = user_message.lower()
        if self._slot_validations:
            for rule in self._slot_validations:
                slot = rule.get("slot")
                required_terms = rule.get("requiresAllTerms") or []
                if slot not in filtered or not required_terms:
                    continue
                if filtered[slot] is True and not all(term in msg_lower for term in required_terms):
                    del filtered[slot]
        # 규칙 기반 보강: LLM이 놓치더라도 자유발화에 명시된 조건을 확정한다.
        self._augment_housing_type(filtered, user_message)
        self._augment_common_slots(filtered, user_message)
        return filtered

    def _augment_common_slots(self, slots: dict[str, Any], message: str) -> None:
        text = message
        # 주택 보유 수
        if not slots.get("home_ownership"):
            if "무주택" in text:
                slots["home_ownership"] = "무주택"
            elif "다주택" in text or "2주택" in text or "이주택" in text:
                slots["home_ownership"] = "2주택"
            elif "1주택" in text or "일주택" in text:
                slots["home_ownership"] = "1주택"
        # 임대차계약 체결 / 보증금 5% 지급 (아직 안 함 표현이면 제외)
        not_yet = any(neg in text for neg in ("안 했", "안했", "못 했", "못했", "아직", "예정", "하려고", "할 예정"))
        if "contract_status" not in slots and not not_yet:
            if any(k in text for k in ("임대차계약", "전세계약", "임대차 계약", "전세 계약")) and any(d in text for d in ("했", "체결", "맺", "완료")):
                slots["contract_status"] = "contracted"
        if "paid_deposit_5_percent" not in slots and not not_yet:
            if ("5%" in text or "5퍼" in text) and any(d in text for d in ("지급", "냈", "지불", "완료", "줬")):
                slots["paid_deposit_5_percent"] = True
        # 재직/소득 유형 (개인사업자 우선, 직장인은 부정 표현 가드)
        if not slots.get("employment_type"):
            if "개인사업자" in text or "자영업" in text:
                slots["employment_type"] = "business_owner"
            elif ("직장인" in text or "재직" in text) and not any(
                neg in text for neg in ("직장인은 아니", "직장인이 아니", "직장인 아니", "직장 안", "재직 안", "직장인이 아닌")
            ):
                slots["employment_type"] = "employee"
        # 소득금액증명원 스크래핑 가능 여부를 명시한 경우만 반영 (정책상 단순 소득증빙은 제외)
        if "income_certificate_scraping_available" not in slots and ("스크래핑" in text or "소득금액증명원" in text):
            if any(neg in text for neg in ("스크래핑 안", "스크래핑이 안", "스크래핑 불가", "스크래핑이 어려", "스크래핑 어려", "스크래핑 못")):
                slots["income_certificate_scraping_available"] = False
            elif "가능" in text or "돼요" in text or "됩니다" in text or "가능해" in text:
                slots["income_certificate_scraping_available"] = True
        # 공동임차인 여부
        if "co_tenant" not in slots and "공동임차인" in text:
            slots["co_tenant"] = not any(neg in text for neg in ("아니", "혼자", "단독"))
        # 규제지역 여부 (명시한 경우)
        if "regulated_area_current" not in slots and "규제지역" in text:
            slots["regulated_area_current"] = not any(neg in text for neg in ("아니", "규제지역이 아", "규제 대상 아", "해당 안", "아님"))

    def _augment_housing_type(self, slots: dict[str, Any], message: str) -> None:
        if slots.get("housing_type"):
            return
        has_apartment = "아파트" in message
        has_low_rise = any(keyword in message for keyword in ("연립", "다세대", "빌라"))
        # 두 유형이 함께 언급되면 모호하므로 추정하지 않고 질문에 맡긴다.
        if has_apartment and not has_low_rise:
            slots["housing_type"] = "아파트"
        elif has_low_rise and not has_apartment:
            slots["housing_type"] = "연립, 다세대"

    def _price_lookup_slots(self, message: str, session: ChatSession) -> dict[str, Any]:
        """사용자가 시세/공시가격 조회를 명시적으로 요청하고 물건 정보가 있을 때만 property_api를 설정한다."""
        request_terms = (
            "시세조회", "시세 조회", "시세를 조회", "시세 확인", "시세 알려", "시세 좀",
            "공시가격 조회", "공시가격을 조회", "공시가격 확인",
        )
        if not any(term in message for term in request_terms):
            return {}
        slots = session.slots
        if not (slots.get("region") or slots.get("address")):
            return {}
        housing = slots.get("housing_type")
        if housing == "아파트":
            return {"property_api": "KB시세조회"}
        if housing == "연립, 다세대":
            return {"property_api": "국토교통부 공시 공동주택가격 조회"}
        return {}

    def _merge_slots(self, session: ChatSession, slots: dict[str, Any]) -> None:
        for key, value in slots.items():
            if value not in (None, "", [], {}):
                session.slots[key] = value

    def _analysis_metadata(self, analysis) -> dict[str, Any]:
        return {
            "source": analysis.source,
            "productHint": analysis.product_hint,
            "entrySection": analysis.entry_section,
            "optionIndex": analysis.option_index,
            "slots": analysis.slots,
            "confidence": analysis.confidence,
            "error": analysis.error,
            "debug": analysis.debug,
        }

    def _trace_events(
        self,
        session: ChatSession,
        step: dict[str, Any],
        source_message: str,
        final_message: str,
        options: list[dict[str, Any]],
        analysis,
        decision: dict[str, Any] | None,
        answer,
    ) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        if analysis:
            events.append(
                {
                    "stage": "NLU",
                    "summary": "사용자 발화를 상품 힌트, 섹션, 선택지, 슬롯으로 구조화",
                    "data": self._analysis_metadata(analysis),
                }
            )
        if decision:
            events.append(
                {
                    "stage": "FLOW_DECISION",
                    "summary": "NLU 결과와 relation flow를 기준으로 다음 step 결정",
                    "data": decision,
                }
            )
        events.append(
            {
                "stage": "OPTION_SOURCE",
                "summary": "현재 화면 선택지는 현재 step의 userAction에서 제공",
                "data": {
                    "productCode": session.product_code,
                    "stepId": step.get("stepId"),
                    "section": step.get("section"),
                    "userActionType": (step.get("userAction") or {}).get("type"),
                    "optionLabels": [option.get("label") for option in options],
                    "sourcePath": "flow.steps[].userAction.options 또는 confirm label",
                },
            }
        )
        events.append(
            {
                "stage": "ANSWER_GENERATION",
                "summary": "선택된 LLM이 현재 step_source와 슬롯을 근거로 최종 상담 문장을 생성",
                "data": {
                    "source": answer.source,
                    "error": answer.error,
                    "sourceBotMessage": source_message,
                    "options": options,
                    "debug": answer.debug,
                },
            }
        )
        events.append(
            {
                "stage": "FINAL_ANSWER",
                "summary": "화면에 출력할 최종 상담 메시지",
                "data": {
                    "sessionId": session.session_id,
                    "modelProvider": session.model_provider,
                    "productCode": session.product_code,
                    "stepId": step.get("stepId"),
                    "section": step.get("section"),
                    "type": step.get("type"),
                    "message": final_message,
                    "options": options,
                    "isTerminal": session.is_terminal,
                },
            }
        )
        return events

    def _integrated_trace_events(
        self,
        session: ChatSession,
        source_message: str,
        options: list[dict[str, Any]],
        analysis,
        decision: dict[str, Any] | None,
        *,
        step_id: str,
        section: str,
        answer_source: str,
        source_path: str,
        is_terminal: bool = False,
    ) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        if analysis:
            events.append(
                {
                    "stage": "NLU",
                    "summary": "사용자 발화를 상품 힌트, 섹션, 선택지, 슬롯으로 구조화",
                    "data": self._analysis_metadata(analysis),
                }
            )
        if decision:
            events.append(
                {
                    "stage": "FLOW_DECISION",
                    "summary": "통합 상담 선택을 원본 few-shot FS04 공통 조건 확인으로 연결",
                    "data": decision,
                }
            )
        events.append(
            {
                "stage": "OPTION_SOURCE",
                "summary": "현재 화면 선택지는 fewshot_jeonsae_loan.json FS04에서 제공",
                "data": {
                    "productCode": session.product_code,
                    "stepId": step_id,
                    "section": section,
                    "userActionType": "select",
                    "optionLabels": [option.get("label") for option in options],
                    "sourcePath": source_path,
                },
            }
        )
        events.append(
            {
                "stage": "FINAL_ANSWER",
                "summary": "화면에 출력할 최종 상담 메시지",
                "data": {
                    "sessionId": session.session_id,
                    "modelProvider": session.model_provider,
                    "productCode": session.product_code,
                    "stepId": step_id,
                    "section": section,
                    "type": "question",
                    "message": source_message,
                    "options": options,
                    "isTerminal": is_terminal,
                    "answerSource": answer_source,
                },
            }
        )
        return events

    def _latest_user_message(self, session: ChatSession) -> str | None:
        for turn in reversed(session.history):
            if turn.role == "user":
                return turn.content
        return None
