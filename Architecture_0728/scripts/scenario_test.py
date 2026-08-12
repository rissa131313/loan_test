from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.data_loader import load_knowledge_base
from app.flow_engine import FlowEngine
from app.schemas import ChatSession


SCENARIO_DIR = ROOT_DIR / "scripts" / "scenarios"


def main() -> None:
    kb = load_knowledge_base()
    engine = FlowEngine(kb)
    scenario_files = sorted(SCENARIO_DIR.glob("*.json"))
    total = 0
    for path in scenario_files:
        data = json.loads(path.read_text(encoding="utf-8"))
        for scenario in data.get("scenarios", []):
            run_scenario(engine, scenario, path.name)
            total += 1
    print(f"scenario_test: ok ({total} scenarios)")


def run_scenario(engine: FlowEngine, scenario: dict[str, Any], file_name: str) -> None:
    initial = scenario.get("initialSession") or {}
    session = ChatSession(**initial)
    session.slots.update(scenario.get("presetSlots") or {})
    response: dict[str, Any] | None = None
    for index, step in enumerate(scenario.get("steps", []), start=1):
        action = step.get("type")
        message = str(step.get("message") or "")
        if action == "start":
            response = engine.start(session, message)
        elif action == "reply":
            response = engine.reply(session, message)
        else:
            raise AssertionError(f"{file_name}:{scenario['name']} step {index}: unknown action {action}")
        assert_response(response, step.get("expect") or {}, file_name, scenario["name"], index)


def assert_response(
    response: dict[str, Any],
    expected: dict[str, Any],
    file_name: str,
    scenario_name: str,
    step_index: int,
) -> None:
    prefix = f"{file_name}:{scenario_name} step {step_index}"
    for key, value in expected.items():
        if key == "messageContains":
            for needle in value:
                assert needle in response["message"], f"{prefix}: message missing {needle!r}"
            continue
        if key == "metadata":
            for path, expected_value in value.items():
                actual = get_path(response.get("metadata") or {}, path)
                assert actual == expected_value, f"{prefix}: metadata {path} expected {expected_value!r}, got {actual!r}"
            continue
        actual = response.get(key)
        assert actual == value, f"{prefix}: {key} expected {value!r}, got {actual!r}"


def get_path(data: dict[str, Any], dotted_path: str) -> Any:
    current: Any = data
    for part in dotted_path.split("."):
        if not isinstance(current, dict):
            return None
        current = current.get(part)
    return current


if __name__ == "__main__":
    main()
