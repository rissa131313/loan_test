from __future__ import annotations

import json
from pathlib import Path
from typing import Any


POLICY_DIR = Path(__file__).resolve().parent.parent / "policy"


class PolicyPack:
    def __init__(self, policy_dir: Path = POLICY_DIR):
        self.policy_dir = policy_dir
        self.slot_filling = self._load_json("slot_filling_fewshots.json")
        self.qa_retrieval = self._load_json("qa_retrieval_fewshots.json")
        self.product_recommendation = self._load_json("product_recommendation_fewshots.json")

    def _load_json(self, name: str) -> dict[str, Any]:
        path = self.policy_dir / name
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def summary(self) -> dict[str, Any]:
        return {
            "policyDir": str(self.policy_dir),
            "slotFillingVersion": self.slot_filling.get("version"),
            "qaRetrievalVersion": self.qa_retrieval.get("version"),
            "productRecommendationVersion": self.product_recommendation.get("version"),
        }

