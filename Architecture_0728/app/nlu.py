from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass
from typing import Any

from .data_loader import KnowledgeBase, infer_entry_section, infer_product_code
from .llm_clients import build_llm_client
from .policy_loader import PolicyPack


@dataclass(frozen=True)
class NLUResult:
    product_hint: str
    entry_section: str
    option_index: int | None
    slots: dict[str, Any]
    confidence: float
    source: str
    error: str | None = None
    debug: dict[str, Any] | None = None


class NLUService:
    def __init__(self, kb: KnowledgeBase):
        self.kb = kb
        self.policy = PolicyPack()

    def analyze(
        self,
        message: str,
        model_provider: str,
        *,
        current_step: dict[str, Any] | None = None,
        known_slots: dict[str, Any] | None = None,
        allow_deterministic: bool = True,
    ) -> NLUResult:
        provider = self._normalize_provider(model_provider)
        deterministic_option = self._deterministic_option_index(message, current_step)
        if allow_deterministic and deterministic_option is not None:
            return NLUResult(
                product_hint="",
                entry_section="",
                option_index=deterministic_option,
                slots={},
                confidence=1.0,
                source="option:deterministic",
                debug={
                    "reason": "message matched the current step option without LLM slot extraction",
                    "optionIndex": deterministic_option,
                },
            )
        if provider == "mock":
            return self._fallback_analyze(message, "mock", current_step=current_step)

        user_prompt = self._user_prompt(message, current_step=current_step, known_slots=known_slots or {})
        try:
            client = build_llm_client(provider)
            raw = self._complete_with_timeout(provider, client, self._system_instruction(), user_prompt)
            parsed = self._parse_json(raw)
            return NLUResult(
                product_hint=str(parsed.get("product_hint") or infer_product_code(message)),
                entry_section=str(parsed.get("entry_section") or infer_entry_section(message)),
                option_index=self._coerce_option_index(parsed.get("option_index")),
                slots=dict(parsed.get("slots") or {}),
                confidence=float(parsed.get("confidence") or 0.0),
                source=provider,
                debug={
                    "llmRequest": {
                        "provider": provider,
                        "systemInstruction": self._system_instruction(),
                        "userPrompt": json.loads(user_prompt),
                        "policyPack": self.policy.summary(),
                    },
                    "llmRawResponse": raw,
                    "parsed": parsed,
                },
            )
        except Exception as exc:
            fallback = self._fallback_analyze(message, f"{provider}:fallback", current_step=current_step)
            return NLUResult(
                product_hint=fallback.product_hint,
                entry_section=fallback.entry_section,
                option_index=fallback.option_index,
                slots=fallback.slots,
                confidence=fallback.confidence,
                source=fallback.source,
                error=exc.__class__.__name__,
                debug={
                    "llmRequest": {
                        "provider": provider,
                        "systemInstruction": self._system_instruction(),
                        "userPrompt": json.loads(user_prompt),
                        "policyPack": self.policy.summary(),
                    },
                    "llmError": {
                        "type": exc.__class__.__name__,
                        "message": str(exc),
                    },
                    "fallback": fallback.debug,
                },
            )

    def available_models(self) -> list[dict[str, str]]:
        return [
            {"provider": "gemma", "label": "Gemma4 31B", "model": "models/gemma-4-31b-it"},
            {"provider": "gpt-oss", "label": "gpt-oss-120b", "model": "gpt-oss-120b"},
            {"provider": "qwen", "label": "Qwen3.6-27B-FP8", "model": "Qwen3.6-27B-FP8"},
            {"provider": "openai", "label": "gpt-4o-mini", "model": "gpt-4o-mini"},
        ]

    def _complete_with_timeout(self, provider: str, client, system_prompt: str, user_prompt: str) -> str:
        timeout_seconds = self._timeout_seconds(provider)
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(client.complete, system_prompt, user_prompt)
        try:
            return future.result(timeout=timeout_seconds)
        except TimeoutError as exc:
            future.cancel()
            raise TimeoutError(f"LLM request timed out after {timeout_seconds:g}s") from exc
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def _timeout_seconds(self, provider: str) -> float:
        if provider == "gemma":
            return float(os.getenv("GEMMA_LLM_TIMEOUT_SECONDS", "45"))
        return float(os.getenv("LLM_TIMEOUT_SECONDS", "12"))

    def _normalize_provider(self, provider: str) -> str:
        value = (provider or "mock").strip().lower()
        if value in {"gpt", "gpt-4o-mini", "openai"}:
            return "openai"
        if value in {"gpt-oss", "gpt_oss", "gpt-oss-120b", "oss", "oss-120b"}:
            return "gpt-oss"
        if value in {"qwen", "qwen3.6-27b-fp8", "qwen3-27b", "qwen3"}:
            return "qwen"
        if value in {"gemma", "gemma4", "gemma-4-31b-it"}:
            return "gemma"
        return "mock"

    def _system_instruction(self) -> str:
        return (
            "너는 전세대출 상담 백엔드의 NLU 모듈이다. "
            "답변 문장을 생성하지 말고 사용자 발화를 JSON으로만 구조화한다. "
            "상품 가능 여부, 한도, 금리, 심사 결과를 판단하거나 추정하지 않는다. "
            "현재 선택지 중 사용자가 고른 의미가 명확하면 option_index를 1부터 시작하는 숫자로 채운다. "
            "선택지 라벨에 포함된 상품명이나 조건을 질문한 것만으로는 선택으로 간주하지 않는다. "
            "사용자가 해당 선택지로 진행/선택/신청하겠다는 의사를 명확히 표현한 경우에만 option_index를 채운다. "
            "한 문장에 Q&A 질문과 선택 의사가 함께 있으면, 질문/비교 대상에 나온 상품명은 선택 근거로 쓰지 말고 "
            "진행하겠다, 신청하겠다, 선택하겠다, 할게처럼 최종 행동을 약속하는 절의 상품명과 선택지 라벨을 대응시킨다. "
            "번호 표현과 선택지 라벨/상품명이 서로 충돌하면 숫자만 기계적으로 따르지 말고, 전체 문맥에서 최종 선택 의도가 명확할 때만 option_index를 채운다. "
            "정정 발화에서는 마지막에 확정하려는 선택지 라벨의 의미를 우선하되, 충돌이 해소되지 않으면 null로 둔다. "
            "slots는 사용자 발화에 명시된 근거가 있는 값만 채우고, 원문 근거가 없으면 생략한다. "
            "개인사업자가 소득금액증명원 스크래핑 가능 여부를 명시하면 income_certificate_scraping_available에 boolean으로 반영한다. "
            "단순히 소득증빙 가능이라고만 한 경우에는 소득금액증명원 스크래핑 가능으로 추정하지 않는다. "
            "키워드만 보고 부정/조건/맥락을 무시해 슬롯을 채우지 않는다. "
            "출력은 JSON 객체 하나만 허용한다."
        )

    def _user_prompt(
        self,
        message: str,
        *,
        current_step: dict[str, Any] | None,
        known_slots: dict[str, Any],
    ) -> str:
        options = []
        if current_step:
            action = current_step.get("userAction") or {}
            if action.get("type") == "confirm":
                options = [action.get("label", "다음")]
            else:
                options = [item.get("label") for item in action.get("options") or []]

        return json.dumps(
            {
                "task": "Extract lease-loan consultation intent, explicitly grounded slots, and current option match.",
                "allowed_product_hints": ["INTEGRATED", "HUG", "SGI", "HF"],
                "allowed_entry_sections": ["PRODUCT", "CUSTOMER", "HOUSING", "LIMIT", "RATE", "APPLY"],
                "output_schema": {
                    "product_hint": "INTEGRATED | HUG | SGI | HF",
                    "entry_section": "PRODUCT | CUSTOMER | HOUSING | LIMIT | RATE | APPLY",
                    "option_index": "number or null",
                    "slots": {
                        "region": "string",
                        "housing_type": "string",
                        "lease_deposit": "number",
                        "home_ownership": "string",
                        "balance_date": "string",
                        "contract_status": "string",
                        "paid_deposit_5_percent": "boolean",
                        "employment_type": "employee | business_owner | none",
                        "employment_period": "string",
                        "income_certificate_scraping_available": "boolean",
                        "co_tenant": "boolean",
                    },
                    "confidence": "0.0 to 1.0",
                },
                "current_step": {
                    "stepId": current_step.get("stepId") if current_step else None,
                    "section": current_step.get("section") if current_step else None,
                    "botMessage": current_step.get("botMessage") if current_step else None,
                    "options": options,
                },
                "known_slots": known_slots,
                "policy_pack": {
                    "slot_filling": self.policy.slot_filling,
                },
                "user_message": message,
            },
            ensure_ascii=False,
        )

    def _parse_json(self, raw: str) -> dict[str, Any]:
        text = raw.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?", "", text).strip()
            text = re.sub(r"```$", "", text).strip()
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end >= start:
            text = text[start : end + 1]
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("NLU output must be a JSON object")
        return data

    def _coerce_option_index(self, value: Any) -> int | None:
        if value in (None, "", "null"):
            return None
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return None
        return parsed if parsed > 0 else None

    def _fallback_analyze(
        self,
        message: str,
        source: str,
        *,
        current_step: dict[str, Any] | None,
    ) -> NLUResult:
        option_index = self._heuristic_option_index(message, current_step)
        return NLUResult(
            product_hint=infer_product_code(message),
            entry_section=infer_entry_section(message),
            option_index=option_index,
            slots={},
            confidence=0.5 if option_index else 0.2,
            source=source,
            debug={
                "fallbackInput": {
                    "message": message,
                    "currentStepId": current_step.get("stepId") if current_step else None,
                },
                "fallbackOutput": {
                    "productHint": infer_product_code(message),
                    "entrySection": infer_entry_section(message),
                    "optionIndex": option_index,
                    "slots": {},
                },
                "reason": "LLM unavailable or mock mode; natural-language slot extraction is intentionally disabled.",
            },
        )

    def _heuristic_option_index(self, message: str, current_step: dict[str, Any] | None) -> int | None:
        normalized = message.strip().lower()
        match = re.fullmatch(r"(\d+)\s*번?", normalized)
        if match:
            return int(match.group(1))
        if not current_step:
            return None
        action = current_step.get("userAction") or {}
        labels = []
        if action.get("type") == "confirm":
            labels = [action.get("label", "다음")]
        else:
            labels = [item.get("label", "") for item in action.get("options") or []]
        for idx, label in enumerate(labels, start=1):
            label_text = str(label).lower()
            if normalized and (normalized in label_text or label_text in normalized):
                return idx
        return None

    def _deterministic_option_index(self, message: str, current_step: dict[str, Any] | None) -> int | None:
        if not current_step:
            return None
        option_index = self._heuristic_option_index(message, current_step)
        if option_index is None:
            return None
        option_count = self._current_step_option_count(current_step)
        if 1 <= option_index <= option_count:
            return option_index
        return None

    def _current_step_option_count(self, current_step: dict[str, Any]) -> int:
        action = current_step.get("userAction") or {}
        if action.get("type") == "confirm":
            return 1
        return len(action.get("options") or [])
