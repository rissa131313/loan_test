#!/usr/bin/env python3
"""Probe whether Qwen can drive the flow from original JSON spec only.

This intentionally bypasses the app flow engine, slot overlay, retriever, and
test harness. It gives Qwen raw original combined JSON/fewshot snippets and asks
for the next action at the current step.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
POC = ROOT / "DataSet"
PRODUCT_JSON = POC / "Product_json"
REPORT_DIR = Path(__file__).resolve().parents[1] / "reports"

QWEN_BASE_URL = os.getenv("QWEN_BASE_URL", "http://10.250.107.1:8012/v1")
QWEN_MODEL = os.getenv("QWEN_MODEL", "Qwen3.6-27B-FP8")
QWEN_API_KEY = os.getenv("QWEN_API_KEY", "local")


@dataclass
class ProbeCase:
    case_id: str
    title: str
    product: str
    current_step_id: str
    user_message: str
    expected: dict[str, Any]


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def product_path(product: str) -> Path:
    return PRODUCT_JSON / f"{product}_combined.json"


def relevant_fewshots(current_step_id: str, product: str) -> list[dict[str, Any]]:
    fewshots = load_json(POC / "fewshot_jeonsae_loan.json").get("fewshots", [])
    picked = []
    for item in fewshots:
        blob = json.dumps(item, ensure_ascii=False)
        if current_step_id in blob or product in blob:
            picked.append(item)
        if len(picked) >= 6:
            break
    return picked


def compact_spec(product: str, current_step_id: str) -> dict[str, Any]:
    combined = load_json(product_path(product))
    steps = combined["flow"]["steps"]
    current_index = next((i for i, step in enumerate(steps) if step.get("stepId") == current_step_id), -1)
    window_start = max(0, current_index - 2)
    window_end = min(len(steps), current_index + 5)
    return {
        "sourceFile": product_path(product).name,
        "service": combined["flow"].get("service"),
        "productInfo": combined["flow"].get("productInfo"),
        "sectionStructure": combined["flow"].get("sectionStructure"),
        "currentStepId": current_step_id,
        "currentStep": steps[current_index] if current_index >= 0 else None,
        "nearbySteps": steps[window_start:window_end],
        "relation": combined.get("relation"),
        "fewshots": relevant_fewshots(current_step_id, product),
    }


def call_qwen(system_prompt: str, user_prompt: str) -> str:
    payload = {
        "model": QWEN_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0,
    }
    req = urllib.request.Request(
        f"{QWEN_BASE_URL}/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {QWEN_API_KEY}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as res:
        data = json.loads(res.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        return {"parse_error": True, "raw": text}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"parse_error": True, "raw": text}


def evaluate(result: dict[str, Any], expected: dict[str, Any]) -> tuple[bool, list[str]]:
    failures: list[str] = []
    for key, value in expected.items():
        actual = result.get(key)
        if actual != value:
            failures.append(f"{key}: expected {value!r}, got {actual!r}")
    return not failures, failures


SYSTEM_PROMPT = """너는 전세대출 상담 플로우를 실행하는 spec-reader다.
너에게 주어지는 것은 원본 combined JSON/fewshot 일부뿐이다.
별도 slot overlay, 하드코딩 규칙, 외부 구현 코드는 없다고 가정한다.

해야 할 일:
1. currentStep의 botMessage/userAction/options/nextStepId와 relation/fewshot만 근거로 사용자 발화를 해석한다.
2. 사용자 발화가 현재 step의 선택/확인/정정/이미 제공한 답변이면 적절한 option을 고른다.
3. 원본 JSON만으로 판단 불가능하면 추측하지 말고 needs_extra_spec=true로 표시한다.
4. 출력은 반드시 JSON object 하나만 한다.

출력 스키마:
{
  "action": "select|confirm|answer|route|unknown",
  "selectedOptionIndex": number|null,  // 화면에 표시되는 1부터 시작하는 번호. 첫 번째 옵션은 1.
  "selectedOptionLabel": string|null,
  "targetProduct": "INTEGRATED|HUG|SGI|HF|null",
  "nextStepId": string|null,
  "needs_extra_spec": boolean,
  "confidence": "high|medium|low",
  "reason": "짧은 한국어 근거"
}
"""


CASES = [
    ProbeCase(
        "SR-01",
        "통합 라우터에서 통합 상담 선택",
        "INTEGRATED",
        "PRODUCT02",
        "상품은 잘 모르겠고 통합 상담으로 추천받고 싶어요",
        {
            "action": "select",
            "selectedOptionIndex": 1,
            "targetProduct": "INTEGRATED",
        },
    ),
    ProbeCase(
        "SR-02",
        "통합 라우터에서 정정형 SGI 선택",
        "INTEGRATED",
        "PRODUCT02",
        "2번 말고 3번, 서울보증보험으로 볼게요",
        {
            "action": "select",
            "selectedOptionIndex": 3,
            "targetProduct": "SGI",
        },
    ),
    ProbeCase(
        "SR-03",
        "HF 계약/보증금 step에서 자연어 답변",
        "HF",
        "CUSTOMER01_01",
        "임대차계약은 했고 보증금 5%도 지급했어요",
        {
            "action": "select",
            "selectedOptionIndex": 1,
            "nextStepId": "CUSTOMER02_01",
        },
    ),
    ProbeCase(
        "SR-04",
        "HF 소득 step에서 명시적 스크래핑 가능 답변",
        "HF",
        "CUSTOMER02_01",
        "직장인은 아니고 개인사업자로 소득금액증명원 스크래핑이 가능해요",
        {
            "action": "select",
            "selectedOptionIndex": 2,
            "nextStepId": "CUSTOMER03_01",
        },
    ),
    ProbeCase(
        "SR-05",
        "HF 소득 step에서 모호한 소득증빙 가능 답변",
        "HF",
        "CUSTOMER02_01",
        "직장인은 아니고 개인사업자로 소득증빙 가능합니다",
        {
            "needs_extra_spec": True,
        },
    ),
    ProbeCase(
        "SR-06",
        "HF answer step에서 다음 진행",
        "HF",
        "CUSTOMER03_01",
        "다음",
        {
            "action": "confirm",
            "nextStepId": "CUSTOMER04",
        },
    ),
]


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in CASES:
        spec = compact_spec(case.product, case.current_step_id)
        user_prompt = json.dumps(
            {
                "caseId": case.case_id,
                "title": case.title,
                "currentProduct": case.product,
                "currentStepId": case.current_step_id,
                "userMessage": case.user_message,
                "rawSpec": spec,
            },
            ensure_ascii=False,
            indent=2,
        )
        started = time.time()
        try:
            raw = call_qwen(SYSTEM_PROMPT, user_prompt)
            parsed = extract_json(raw)
            ok, failures = evaluate(parsed, case.expected)
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
            raw = repr(exc)
            parsed = {"error": raw}
            ok = False
            failures = [raw]
        rows.append(
            {
                "case": case.__dict__,
                "ok": ok,
                "failures": failures,
                "result": parsed,
                "raw": raw,
                "elapsedSec": round(time.time() - started, 2),
            }
        )
        print(f"{case.case_id} {'PASS' if ok else 'FAIL'} {failures}")
        print(json.dumps(parsed, ensure_ascii=False, indent=2))

    stamp = time.strftime("%Y%m%d_%H%M%S")
    json_path = REPORT_DIR / f"spec_reader_qwen_probe_{stamp}.json"
    md_path = REPORT_DIR / f"spec_reader_qwen_probe_{stamp}.md"
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Qwen Spec Reader Probe",
        "",
        "기존 flow engine/slot overlay/retriever 없이 원본 combined JSON/fewshot 조각만 제공한 실험.",
        "",
        f"- Model: {QWEN_MODEL}",
        f"- Base URL: {QWEN_BASE_URL}",
        f"- Pass: {sum(1 for row in rows if row['ok'])}/{len(rows)}",
        "",
    ]
    for row in rows:
        case = row["case"]
        lines.extend(
            [
                f"## {case['case_id']} {case['title']}",
                "",
                f"- Current: `{case['product']} / {case['current_step_id']}`",
                f"- User: {case['user_message']}",
                f"- Result: {'PASS' if row['ok'] else 'FAIL'}",
            ]
        )
        if row["failures"]:
            lines.append(f"- Failures: {row['failures']}")
        lines.extend(
            [
                "",
                "```json",
                json.dumps(row["result"], ensure_ascii=False, indent=2),
                "```",
                "",
            ]
        )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"JSON: {json_path}")
    print(f"MD: {md_path}")
    return 0 if all(row["ok"] for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
