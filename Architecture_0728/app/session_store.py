from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .schemas import ChatSession, session_from_dict


STORE_DIR = Path(__file__).resolve().parent.parent / "session_store"


def load_sessions() -> dict[str, ChatSession]:
    STORE_DIR.mkdir(exist_ok=True)
    sessions: dict[str, ChatSession] = {}
    for path in sorted(STORE_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            session = session_from_dict(data)
            sessions[session.session_id] = session
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            continue
    return sessions


def save_session(session: ChatSession) -> None:
    STORE_DIR.mkdir(exist_ok=True)
    path = _session_path(session.session_id)
    path.write_text(json.dumps(asdict(session), ensure_ascii=False, indent=2), encoding="utf-8")


def list_session_summaries(sessions: dict[str, ChatSession]) -> list[dict[str, Any]]:
    summaries = []
    for session in sessions.values():
        summaries.append(
            {
                "sessionId": session.session_id,
                "productCode": session.product_code,
                "modelProvider": session.model_provider,
                "currentStepId": session.current_step_id,
                "isTerminal": session.is_terminal,
                "turnCount": len(session.history),
                "lastUserMessage": _last_message(session, "user"),
                "lastAssistantMessage": _last_message(session, "assistant"),
            }
        )
    summaries.sort(key=lambda item: (item["modelProvider"], item["sessionId"]))
    return summaries


def _last_message(session: ChatSession, role: str) -> str | None:
    for turn in reversed(session.history):
        if turn.role == role:
            return turn.content
    return None


def _session_path(session_id: str) -> Path:
    safe_id = "".join(ch for ch in session_id if ch.isalnum() or ch in {"-", "_"})
    return STORE_DIR / f"{safe_id}.json"
