from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass
from typing import Any

from .llm_clients import build_llm_client


@dataclass(frozen=True)
class GeneratedAnswer:
    message: str
    source: str
    error: str | None = None
    debug: dict[str, Any] | None = None


class AnswerGenerator:
    def __init__(self, system_prompt: str = "", fewshot: dict[str, Any] | None = None):
        self.source_system_prompt = system_prompt.strip()
        self.fewshot = fewshot or {}

    def generate(
        self,
        *,
        model_provider: str,
        user_message: str | None,
        base_bot_message: str,
        options: list[dict[str, Any]],
        product_code: str,
        step: dict[str, Any],
        slots: dict[str, Any],
    ) -> GeneratedAnswer:
        provider = (model_provider or "mock").strip().lower()
        fallback_message = self._with_numbered_options(base_bot_message, options)
        if provider == "mock":
            return GeneratedAnswer(
                message=fallback_message,
                source="template",
                debug={"reason": "mock provider uses source template"},
            )

        system_prompt = self._system_prompt(product_code)
        user_prompt = self._user_prompt(
            user_message=user_message,
            base_bot_message=base_bot_message,
            options=options,
            product_code=product_code,
            step=step,
            slots=slots,
        )

        try:
            client = build_llm_client(provider)
            raw = self._complete_with_timeout(provider, client, system_prompt, user_prompt)
            message = self._normalize_message(raw, options)
            return GeneratedAnswer(
                message=message,
                source=provider,
                debug={
                    "llmRequest": {
                        "provider": provider,
                        "systemInstruction": system_prompt,
                        "userPrompt": json.loads(user_prompt),
                    },
                    "llmRawResponse": raw,
                    "normalizedMessage": message,
                },
            )
        except Exception as exc:
            return GeneratedAnswer(
                message=fallback_message,
                source=f"{provider}:fallback",
                error=exc.__class__.__name__,
                debug={
                    "llmRequest": {
                        "provider": provider,
                        "systemInstruction": system_prompt,
                        "userPrompt": json.loads(user_prompt),
                    },
                    "llmError": {
                        "type": exc.__class__.__name__,
                        "message": str(exc),
                    },
                    "fallbackMessage": fallback_message,
                },
            )

    def _complete_with_timeout(self, provider: str, client, system_prompt: str, user_prompt: str) -> str:
        timeout_seconds = self._timeout_seconds(provider)
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(client.complete, system_prompt, user_prompt)
        try:
            return future.result(timeout=timeout_seconds)
        except TimeoutError as exc:
            future.cancel()
            raise TimeoutError(f"Answer generation timed out after {timeout_seconds:g}s") from exc
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def _timeout_seconds(self, provider: str) -> float:
        if provider == "gemma":
            return float(
                os.getenv(
                    "GEMMA_ANSWER_LLM_TIMEOUT_SECONDS",
                    os.getenv("GEMMA_LLM_TIMEOUT_SECONDS", "45"),
                )
            )
        return float(os.getenv("ANSWER_LLM_TIMEOUT_SECONDS", os.getenv("LLM_TIMEOUT_SECONDS", "12")))

    def _system_prompt(self, product_code: str = "") -> str:
        # MORTGAGE(주택담보대출)와 JEONSE(전세대출) 상담은 완전히 분리된 Domain이므로,
        # 실제 LLM 호출 시 스스로를 소개하는 문장도 현재 진행 중인 Domain에 맞춰야 한다.
        # (mock provider는 이 프롬프트를 사용하지 않고 source_bot_message 템플릿만 반환한다.)
        is_mortgage = (product_code or "").upper() == "MORTGAGE"
        role_sentence = (
            "너는 신한은행 주택담보대출 상담 AI다. "
            if is_mortgage
            else "너는 신한은행 쏠편한 전세대출 상담 AI다. "
        )
        guardrails = (
            f"{role_sentence}"
            "제공된 source_bot_message와 slots 범위 안에서만 고객 응답 문장을 생성한다. "
            "source_bot_message가 현재 플로우의 정답 본문이므로 문장 흐름, 목록 순서, 고객에게 요구하는 다음 행동을 임의로 바꾸지 않는다. "
            "표현을 다듬을 수는 있지만 source_bot_message의 상품명, 금액, 기간, 질문, 안내 목적을 누락하거나 다른 질문으로 대체하지 않는다. "
            "slots는 고객이 제공한 정보로만 취급하고, slots를 사용해 한도·LTV·가능 여부·금리·심사 결과를 계산하거나 추론하지 않는다. "
            "대출 가능 여부, 고객별 한도, 금리, 심사 결과를 제공된 근거 없이 확정하지 않는다. "
            "source_bot_message에 없는 숫자 계산, 비율 계산, 고객별 산출값을 만들지 않는다. "
            "사용자가 가능 여부나 한도를 물어도 현재 step이 조건 확인 단계라면 단정하지 말고 필요한 확인을 이어간다. "
            "내부 JSON 키, stepId, nodeId, 파일명, 개발용 메타데이터는 절대 노출하지 않는다. "
            "선택지가 있으면 options의 label을 그대로 유지해서 마지막에 번호 목록으로 출력한다. "
            "선택지가 있는 경우 options에 없는 행동을 유도하는 질문이나 안내를 만들지 않는다. "
            "latest_user_message는 현재 step으로 진입하게 만든 이전 사용자 입력일 수 있으므로, 현재 step options에 대한 선택으로 간주하지 않는다. "
            "현재 step의 선택지를 아직 사용자가 고르지 않았다면 어떤 항목을 선택했다고 말하지 않는다. "
            "답변은 자연스러운 한국어 상담 문장으로 출력하되, 고객이 읽기 쉽도록 Markdown 형식으로 깔끔하게 가공한다. "
            "이 서식 규칙은 필수이며, source_bot_message의 '내용'은 그대로 두고 '표현 형식'만 다듬는 것이므로 내용 추가 금지 규칙에 위배되지 않는다. "
            "상품명·보증기관명(SGI/HUG/HF 등)·금액·한도·기간·핵심 조건 키워드는 **굵게** 강조한다. "
            "두 개 이상 나열되는 상품·조건·서류·안내 항목은 '- '로 시작하는 불릿 목록으로 분리해서 정리한다. "
            "이모지는 남발하지 않는다. 일반 문장·불릿 앞에는 이모지를 붙이지 않으며, 아래의 정해진 항목 라벨에 한해서만 한 항목에 1개까지 절제해서 사용한다: "
            "금액·한도 💰, 기간 🗓️, 조건·자격 ✅, 서류 📄, 주의·제한 ⚠️. 그 외 임의의 이모지(📌🏦🟦😊 등)는 사용하지 않는다. "
            "여러 상품(SGI/HUG/HF)의 한도·기간·조건 등을 나란히 비교하는 내용이면, 불릿 대신 Markdown 표로 정리한다. "
            "표는 반드시 헤더 행과 '| --- | --- |' 구분선을 포함한 GFM 형식으로 작성하고, 표 안의 셀에는 이모지를 넣지 않는다. 비교가 아닌 단순 안내는 표로 만들지 않는다. "
            "서식(굵게·이모지·목록·표) 때문에 source_bot_message의 숫자, 상품명, 질문 의도, 안내 순서가 바뀌거나 누락되어서는 절대 안 된다. "
            "선택지(options)는 강조나 이모지 없이 원래 label 그대로 번호 목록으로만 출력한다. "
            "코드블록과 제목(#)은 사용하지 않는다."
        )
        if self.source_system_prompt:
            return f"{self.source_system_prompt}\n\n[현재 step 답변 생성 보강 규칙]\n{guardrails}"
        return guardrails

    def _user_prompt(
        self,
        *,
        user_message: str | None,
        base_bot_message: str,
        options: list[dict[str, Any]],
        product_code: str,
        step: dict[str, Any],
        slots: dict[str, Any],
    ) -> str:
        return json.dumps(
            {
                "task": "Generate the final customer-facing response for the current lease-loan consultation step.",
                "product_code": product_code,
                "current_step": {
                    "section": step.get("section"),
                    "type": step.get("type"),
                    "source_bot_message": base_bot_message,
                    "options": [option.get("label") for option in options],
                },
                "known_customer_slots": slots,
                "fewshot_operating_rules": self.fewshot.get("operatingRules", {}),
                "flow_trigger_context": (
                    "The user's previous message has already been consumed by the flow engine to enter "
                    "the current step, so it is intentionally not provided as a current-step answer."
                ),
                "hard_constraints": [
                    "Treat source_bot_message as the canonical content for the current flow step.",
                    "Do not replace the source_bot_message's next action with another question or action.",
                    "Preserve all product names, amounts, periods, comparison items, and guidance intent from source_bot_message.",
                    "latest_user_message is not a selection for current_step.options.",
                    "Do not say the user selected, chose, confirmed, or wants any current_step option unless source_bot_message explicitly says so.",
                    "When current_step.options exist, ask the user to choose from them neutrally.",
                    "Do not add financial facts absent from source_bot_message or known_customer_slots.",
                    "Do not calculate LTV, customer-specific limits, rates, eligibility, or screening result from known_customer_slots.",
                    "Do not decide eligibility, limit, rate, or screening result unless source_bot_message explicitly says that exact result.",
                    "You may acknowledge collected slots, but only to say they will be considered in later checks.",
                    "If the user asks whether they are eligible before required checks are complete, say that you will confirm the needed conditions first.",
                    "If options exist, preserve every option label exactly and number them from 1.",
                    "If options exist, do not invite any action that is not represented by those options.",
                    "Do not output JSON or internal metadata.",
                ],
                "bad_examples": [
                    "고객님의 전세금 5억 기준 80%인 4억까지 가능합니다.",
                    "현재 조건으로는 HUG가 가능합니다.",
                    "무주택이므로 대출 가능성이 높습니다.",
                    "고객님, 통합 상담을 선택하셨습니다.",
                    "선택하신 상품으로 진행하겠습니다.",
                ],
            },
            ensure_ascii=False,
        )

    def _normalize_message(self, raw: str, options: list[dict[str, Any]]) -> str:
        message = raw.strip()
        if message.startswith("```"):
            message = message.strip("`").strip()
            if message.lower().startswith("text"):
                message = message[4:].strip()
        if not message:
            raise ValueError("Generated answer is empty")

        if options:
            # The model may mention an option word in prose ("네") without actually
            # rendering it as a selectable item. Keep selectable options canonical.
            lines = [
                line
                for line in message.splitlines()
                if not re.match(r"^\s*\d+\.\s+", line)
            ]
            message = "\n".join(lines).strip()
            numbered = "\n".join(
                f"{idx}. {option['label']}" for idx, option in enumerate(options, start=1)
            )
            message = f"{message}\n\n{numbered}" if message else numbered
        return message

    def _with_numbered_options(self, base_bot_message: str, options: list[dict[str, Any]]) -> str:
        if not options:
            return base_bot_message
        numbered = "\n".join(f"{idx}. {option['label']}" for idx, option in enumerate(options, start=1))
        return f"{base_bot_message}\n\n{numbered}" if base_bot_message else numbered
