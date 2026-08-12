from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4


@dataclass
class ChatTurn:
    role: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ChatSession:
    session_id: str = field(default_factory=lambda: uuid4().hex)
    product_code: str = "INTEGRATED"
    # 상위 상담 영역. "MORTGAGE" | "JEONSE" | None(아직 미결정 - 최초 진입 화면 대기 중)
    loan_domain: str | None = None
    model_provider: str = "mock"
    current_step_id: str | None = None
    history: list[ChatTurn] = field(default_factory=list)
    slots: dict[str, Any] = field(default_factory=dict)
    flow_state: dict[str, Any] = field(default_factory=dict)
    is_terminal: bool = False
    # Domain 전환 확인 대기 상태. 확인 대상 domain("MORTGAGE"|"JEONSE") 또는 None.
    pending_domain_switch: str | None = None
    # 전환 확인 중 거절 시 복원할 이전 상담 상태 스냅샷.
    previous_step_id: str | None = None
    previous_product_code: str | None = None
    previous_slots: dict[str, Any] = field(default_factory=dict)
    previous_flow_state: dict[str, Any] = field(default_factory=dict)
    previous_is_terminal: bool = False


def session_from_dict(data: dict[str, Any]) -> ChatSession:
    history = [
        ChatTurn(
            role=str(item.get("role") or ""),
            content=str(item.get("content") or ""),
            metadata=dict(item.get("metadata") or {}),
        )
        for item in data.get("history", [])
        if isinstance(item, dict)
    ]
    return ChatSession(
        session_id=str(data.get("session_id") or data.get("sessionId") or uuid4().hex),
        product_code=str(data.get("product_code") or data.get("productCode") or "INTEGRATED"),
        loan_domain=data.get("loan_domain") or data.get("loanDomain"),
        model_provider=str(data.get("model_provider") or data.get("modelProvider") or "mock"),
        current_step_id=data.get("current_step_id") or data.get("currentStepId"),
        history=history,
        slots=dict(data.get("slots") or {}),
        flow_state=dict(data.get("flow_state") or data.get("flowState") or {}),
        is_terminal=bool(data.get("is_terminal") or data.get("isTerminal") or False),
        pending_domain_switch=data.get("pending_domain_switch") or data.get("pendingDomainSwitch"),
        previous_step_id=data.get("previous_step_id") or data.get("previousStepId"),
        previous_product_code=data.get("previous_product_code") or data.get("previousProductCode"),
        previous_slots=dict(data.get("previous_slots") or data.get("previousSlots") or {}),
        previous_flow_state=dict(data.get("previous_flow_state") or data.get("previousFlowState") or {}),
        previous_is_terminal=bool(data.get("previous_is_terminal") or data.get("previousIsTerminal") or False),
    )
