from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import repeated_qwen_edge_scenarios as phase2
import repeated_qwen_phase3_scenarios as phase3
import repeated_qwen_phase4_scenarios as phase4
import repeated_qwen_phase5_scenarios as phase5
import repeated_qwen_scenarios as phase1


REPORT_DIR = Path(__file__).resolve().parent.parent / "reports"
PROVIDER = (sys.argv[1] if len(sys.argv) > 1 else os.getenv("SCENARIO_PROVIDER", "qwen")).strip()

PHASES = [
    ("P1", "Phase 1 Core", phase1),
    ("P2", "Phase 2 Edge", phase2),
    ("P3", "Phase 3", phase3),
    ("P4", "Phase 4", phase4),
    ("P5", "Phase 5", phase5),
]


def run_all_once() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for phase_id, phase_name, module in PHASES:
        module.PROVIDER = PROVIDER
        scenarios = module.scenarios()
        print(f"\n== {phase_id} {phase_name}: {len(scenarios)} scenarios ==", flush=True)
        for index, scenario in enumerate(scenarios, start=1):
            started = time.perf_counter()
            print(f"RUN {phase_id}-{index:02d} {scenario.name}", flush=True)
            try:
                result = module.run_scenario(scenario, 1)
            except Exception as exc:  # noqa: BLE001 - keep whole batch running.
                result = {
                    "scenario": scenario.name,
                    "objective": scenario.objective,
                    "iteration": 1,
                    "ok": False,
                    "elapsedSec": None,
                    "error": str(exc),
                    "checks": [{"name": "exception", "ok": False, "error": str(exc)}],
                    "turns": [],
                }
            result["phaseId"] = phase_id
            result["phaseName"] = phase_name
            result["provider"] = PROVIDER
            result["phaseScenarioIndex"] = index
            result["globalScenarioIndex"] = len(results) + 1
            if result.get("elapsedSec") is None:
                result["elapsedSec"] = round(time.perf_counter() - started, 2)
            results.append(result)
            print(f"  {'PASS' if result['ok'] else 'FAIL'} ({result['elapsedSec']}s)", flush=True)
    return results


def final_response(result: dict[str, Any]) -> dict[str, Any]:
    turns = result.get("turns") or []
    if not turns:
        return {}
    return turns[-1].get("response") or {}


def write_reports(results: list[dict[str, Any]]) -> tuple[Path, Path]:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    provider_slug = PROVIDER.replace("-", "_").replace(".", "_")
    json_path = REPORT_DIR / f"{provider_slug}_all_phases_once_{stamp}.json"
    md_path = REPORT_DIR / f"{provider_slug}_all_phases_once_{stamp}.md"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [f"# {PROVIDER} All Phases Once Report", ""]
    lines.append(f"- provider: {PROVIDER}")
    lines.append(f"- total: {len(results)}")
    lines.append(f"- pass: {sum(1 for item in results if item.get('ok'))}/{len(results)}")
    lines.append("")

    for phase_id, phase_name, _module in PHASES:
        items = [item for item in results if item.get("phaseId") == phase_id]
        passed = sum(1 for item in items if item.get("ok"))
        lines.extend([f"## {phase_id} {phase_name}", "", f"- pass: {passed}/{len(items)}", ""])
        for item in items:
            status = "PASS" if item.get("ok") else "FAIL"
            scenario_no = f"{phase_id}-{int(item.get('phaseScenarioIndex') or 0):02d}"
            lines.append(f"### {scenario_no} {item.get('scenario')}")
            lines.append(f"- result: {status}")
            lines.append(f"- elapsed: {item.get('elapsedSec')}s")
            lines.append(f"- objective: {item.get('objective')}")
            failed = [check for check in item.get("checks", []) if not check.get("ok")]
            if failed:
                lines.append(f"- failed checks: {', '.join(str(check.get('name')) for check in failed)}")
                final = final_response(item)
                lines.append(
                    "- final: "
                    f"{final.get('productCode')} / {final.get('stepId')} / {final.get('answerSource')}"
                )
                message = str(final.get("message") or "").replace("\n", " ")
                lines.append(f"- message: {message[:900]}")
            lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def main() -> None:
    results = run_all_once()
    json_path, md_path = write_reports(results)
    print("\nSUMMARY", flush=True)
    for phase_id, phase_name, _module in PHASES:
        items = [item for item in results if item.get("phaseId") == phase_id]
        passed = sum(1 for item in items if item.get("ok"))
        print(f"{phase_id} {phase_name}: {passed}/{len(items)}", flush=True)
    print(f"TOTAL: {sum(1 for item in results if item.get('ok'))}/{len(results)}", flush=True)
    print(f"JSON_REPORT={json_path}", flush=True)
    print(f"MD_REPORT={md_path}", flush=True)


if __name__ == "__main__":
    main()
