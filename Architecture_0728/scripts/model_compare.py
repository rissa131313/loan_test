from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.data_loader import load_knowledge_base
from app.flow_engine import FlowEngine
from app.schemas import ChatSession


SCENARIO_DIR = ROOT_DIR / "scripts" / "scenarios"
REPORT_DIR = ROOT_DIR / "reports"


def main() -> None:
    args = parse_args()
    kb = load_knowledge_base()
    engine = FlowEngine(kb)
    scenarios = load_scenarios(args.scenario)
    providers = [item.strip() for item in args.providers.split(",") if item.strip()]
    results = []
    for provider in providers:
        for scenario in scenarios:
            results.append(run_model_scenario(engine, provider, scenario))
    report_path = write_report(results, providers)
    print(f"model_compare: wrote {report_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run model comparison over scenario files.")
    parser.add_argument(
        "--providers",
        default="gemma,gpt-oss,openai",
        help="Comma-separated providers. Use mock for local engine-only verification.",
    )
    parser.add_argument(
        "--scenario",
        default="core_flows.json",
        help="Scenario file name under scripts/scenarios.",
    )
    return parser.parse_args()


def load_scenarios(file_name: str) -> list[dict[str, Any]]:
    path = SCENARIO_DIR / file_name
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("scenarios", [])


def run_model_scenario(engine: FlowEngine, provider: str, scenario: dict[str, Any]) -> dict[str, Any]:
    initial = scenario.get("initialSession") or {}
    session = ChatSession(**initial)
    session.slots.update(scenario.get("presetSlots") or {})
    session.model_provider = engine.nlu._normalize_provider(provider)
    rows = []
    ok = True
    error: str | None = None
    for index, step in enumerate(scenario.get("steps", []), start=1):
        try:
            response = run_step(engine, session, step, provider)
            expectation_errors = check_expectations(response, step.get("expect") or {})
            if expectation_errors:
                ok = False
            rows.append(
                {
                    "index": index,
                    "input": step.get("message"),
                    "stepId": response.get("stepId"),
                    "productCode": response.get("productCode"),
                    "isTerminal": response.get("isTerminal"),
                    "nluSource": (response.get("metadata") or {}).get("nluSource"),
                    "answerSource": (response.get("metadata") or {}).get("answerSource"),
                    "nluError": (response.get("metadata") or {}).get("nluError"),
                    "answerError": (response.get("metadata") or {}).get("answerError"),
                    "expectationErrors": expectation_errors,
                }
            )
        except Exception as exc:
            ok = False
            error = f"{exc.__class__.__name__}: {exc}"
            rows.append({"index": index, "input": step.get("message"), "error": error})
            break
    return {"provider": provider, "scenario": scenario.get("name"), "ok": ok, "error": error, "rows": rows}


def run_step(engine: FlowEngine, session: ChatSession, step: dict[str, Any], provider: str) -> dict[str, Any]:
    action = step.get("type")
    message = str(step.get("message") or "")
    if action == "start":
        return engine.start(session, message, model_provider=provider)
    if action == "reply":
        return engine.reply(session, message)
    raise ValueError(f"Unknown scenario step type: {action}")


def check_expectations(response: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    errors = []
    for key, value in expected.items():
        if key == "messageContains":
            for needle in value:
                if needle not in response.get("message", ""):
                    errors.append(f"message missing {needle!r}")
            continue
        if key == "metadata":
            for path, expected_value in value.items():
                actual = get_path(response.get("metadata") or {}, path)
                if actual != expected_value:
                    errors.append(f"metadata {path} expected {expected_value!r}, got {actual!r}")
            continue
        actual = response.get(key)
        if actual != value:
            errors.append(f"{key} expected {value!r}, got {actual!r}")
    return errors


def get_path(data: dict[str, Any], dotted_path: str) -> Any:
    current: Any = data
    for part in dotted_path.split("."):
        if not isinstance(current, dict):
            return None
        current = current.get(part)
    return current


def write_report(results: list[dict[str, Any]], providers: list[str]) -> Path:
    REPORT_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = REPORT_DIR / f"model_compare_{timestamp}.md"
    lines = [
        "# Model Compare Report",
        "",
        f"- Providers: {', '.join(providers)}",
        f"- Generated: {timestamp}",
        "",
        "| Provider | Scenario | Result | Error |",
        "|---|---|---|---|",
    ]
    for result in results:
        lines.append(
            f"| {result['provider']} | {result['scenario']} | {'OK' if result['ok'] else 'FAIL'} | {result.get('error') or ''} |"
        )
    for result in results:
        lines.extend(["", f"## {result['provider']} / {result['scenario']}", ""])
        for row in result["rows"]:
            if row.get("error"):
                lines.append(f"- Step {row['index']} `{row['input']}`: ERROR {row['error']}")
                continue
            errors = "; ".join(row.get("expectationErrors") or [])
            lines.append(
                "- Step {index} `{input}` -> {productCode}/{stepId}, terminal={isTerminal}, "
                "nlu={nluSource}, answer={answerSource}{suffix}".format(
                    **row,
                    suffix=f", errors={errors}" if errors else "",
                )
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    main()
