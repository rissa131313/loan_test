from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from .data_loader import KnowledgeBase


@dataclass(frozen=True)
class IndexedDocument:
    kind: str
    tokens: set[str]
    text: str
    metadata: dict[str, Any]


class QAIndex:
    def __init__(self, kb: KnowledgeBase):
        self.kb = kb
        self.qa_docs = self._build_qa_docs()
        self.source_docs = self._build_source_docs()
        # MORTGAGE 전용 Q&A는 JEONSE의 qa_docs와 물리적으로 분리된 별도 리스트로 색인한다.
        # search_qa()는 이 리스트를 절대 참조하지 않고, search_mortgage_qa()만 이 리스트를 본다.
        self.mortgage_qa_docs = self._build_mortgage_qa_docs()
        self._idf = self._build_idf([*self.qa_docs, *self.source_docs, *self.mortgage_qa_docs])

    def search_qa(
        self,
        user_message: str,
        *,
        plan: dict[str, Any] | None = None,
        current_product_code: str = "INTEGRATED",
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        plan = plan or {}
        query_tokens = self.query_tokens(user_message, plan)
        if len(query_tokens) < 2:
            return []
        scored = []
        for doc in self.qa_docs:
            score, overlap = self._score_doc(query_tokens, doc)
            if score <= 0:
                continue
            product = str(doc.metadata.get("product") or "")
            planned_product = str(plan.get("product") or "").upper()
            if planned_product in {"HUG", "SGI", "HF"} and product in {"HUG", "SGI", "HF"} and product != planned_product:
                continue
            if planned_product and product == planned_product:
                score += 1.5
            elif planned_product and product in {"COMMON", "COMPARE"}:
                score += 0.15
            elif planned_product and product in {"HUG", "SGI", "HF"}:
                score -= 3.0
            elif not planned_product and current_product_code == "INTEGRATED":
                if product == "COMMON":
                    score += 1.0
                elif product in {"HUG", "SGI", "HF"}:
                    score -= 0.35
            if self._is_multi_product_question(user_message) and product == "COMMON":
                score += 1.3
            elif self._is_multi_product_question(user_message) and product in {"HUG", "SGI", "HF"}:
                score -= 0.8
            if current_product_code in {"HUG", "SGI", "HF"} and product == current_product_code:
                score += 0.08
            if plan.get("category") and doc.metadata.get("category") == plan.get("category"):
                score += 0.18
            if plan.get("intent") and doc.metadata.get("intent") == plan.get("intent"):
                score += 0.14
            if not self._satisfies_constraints(doc.tokens, plan):
                score -= 0.35
            if score <= 0.18:
                continue
            scored.append((score, overlap, doc))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [self._qa_result(doc, score, overlap) for score, overlap, doc in scored[:limit]]

    def search_sources(
        self,
        product_code: str,
        user_message: str,
        *,
        match: dict[str, Any],
        plan: dict[str, Any] | None = None,
        limit: int = 8,
        broad: bool = False,
    ) -> list[dict[str, Any]]:
        plan = plan or {}
        query_text = " ".join(
            [
                user_message,
                str(match.get("user_question") or ""),
                str(match.get("category") or ""),
                str(match.get("intent") or ""),
                str(plan.get("query") or ""),
                " ".join(str(item) for item in plan.get("search_terms") or []),
                " ".join(str(item) for item in plan.get("must_include") or []),
            ]
        )
        query_tokens = self.tokens(query_text)
        scored = []
        for doc in self.source_docs:
            if doc.metadata.get("productCode") != product_code:
                continue
            if not broad and not self._section_allowed(doc.metadata.get("section"), match, query_tokens):
                continue
            score, overlap = self._score_doc(query_tokens, doc)
            if score <= 0:
                continue
            if not self._satisfies_constraints(doc.tokens, plan):
                score -= 0.35
            score += self._field_score(doc, match, query_tokens)
            score -= self._generic_penalty(doc, query_tokens)
            if score <= 0.2:
                continue
            source_text = " ".join(
                [
                    str(doc.metadata.get("botMessage") or ""),
                    str(doc.metadata.get("actionText") or ""),
                ]
            )
            text = self.relevant_text(source_text or str(doc.text), query_tokens)
            scored.append((score, overlap, doc, text))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [self._source_result(doc, score, overlap, text, "broad_scan" if broad else "indexed_search") for score, overlap, doc, text in scored[:limit]]

    def search_mortgage_qa(self, user_message: str, *, limit: int = 3) -> list[dict[str, Any]]:
        """MORTGAGE 전용 Q&A만 검색한다. JEONSE qa_docs/source_docs는 절대 참조하지 않는다."""
        query_tokens = self.tokens(user_message)
        if len(query_tokens) < 2:
            return []
        scored = []
        for doc in self.mortgage_qa_docs:
            score, overlap = self._score_doc(query_tokens, doc)
            if score <= 0.18:
                continue
            scored.append((score, overlap, doc))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [self._qa_result(doc, score, overlap) for score, overlap, doc in scored[:limit]]

    def query_tokens(self, user_message: str, plan: dict[str, Any]) -> set[str]:
        parts = [
            user_message,
            str(plan.get("product") or ""),
            str(plan.get("category") or ""),
            str(plan.get("intent") or ""),
            str(plan.get("query") or ""),
            " ".join(str(item) for item in plan.get("search_terms") or []),
            " ".join(str(item) for item in plan.get("must_include") or []),
        ]
        return self.tokens(" ".join(parts))

    def tokens(self, text: str) -> set[str]:
        normalized = re.sub(r"[^0-9A-Za-z가-힣]+", " ", text.lower())
        raw = [token for token in normalized.split() if len(token) >= 2]
        expanded: set[str] = set()
        for token in raw:
            expanded.add(token)
            stripped = re.sub(r"(으로|에서|에게|께서|부터|까지|처럼|보다|이고|이며|은|는|이|가|을|를|의|와|과|도|로|야|요)$", "", token)
            if len(stripped) >= 2:
                expanded.add(stripped)
            if re.search(r"[가-힣]", token):
                compact = stripped or token
                for size in (2, 3, 4):
                    if len(compact) >= size:
                        expanded.update(compact[idx : idx + size] for idx in range(len(compact) - size + 1))
            if "서울보증" in token:
                expanded.update({"sgi", "서울보증", "서울보증보험"})
            if "주택도시보증" in token:
                expanded.update({"hug", "주택도시보증", "주택도시보증공사"})
            if "주택금융" in token or "주금공" in token:
                expanded.update({"hf", "주택금융공사", "주금공"})
            if "집주인" in token:
                expanded.update({"임대인", "계좌"})
            if "통장" in token:
                expanded.update({"계좌", "입금"})
        return expanded

    def relevant_text(self, message: str, query_tokens: set[str]) -> str:
        compact = re.sub(r"\s+", " ", message).strip()
        parts = [part.strip() for part in re.split(r"(?<=[.!?。])\s+| - ", compact) if part.strip()]
        if not parts:
            return compact
        scored = []
        for part in parts:
            part_tokens = self.tokens(part)
            overlap = query_tokens & part_tokens
            score = sum(self._idf.get(token, 1.0) for token in overlap)
            if score > 0:
                scored.append((score, part))
        if not scored:
            return compact
        scored.sort(key=lambda item: item[0], reverse=True)
        return " ".join(part for _, part in scored[:2])

    def _build_qa_docs(self) -> list[IndexedDocument]:
        docs = []
        for item in self.kb.qa.get("questions", []):
            text = " ".join(
                [
                    str(item.get("product") or ""),
                    str(item.get("category") or ""),
                    str(item.get("intent") or ""),
                    str(item.get("angle") or ""),
                    str(item.get("user_question") or ""),
                ]
            )
            docs.append(IndexedDocument(kind="qa", tokens=self.tokens(text), text=text, metadata=dict(item)))

        for item in self.kb.qa_dataset.get("데이터셋", []):
            keywords = str(item.get("조합키워드") or "")
            facts = item.get("근거사실") or []
            facts_text = " ".join(str(f.get("내용") or "") for f in facts)
            combined_text = " ".join([keywords, facts_text])
            tokens = self.tokens(combined_text)
            for product_code in (item.get("참조상품") or ["COMMON"]):
                docs.append(IndexedDocument(
                    kind="qa_dataset",
                    tokens=tokens,
                    text=combined_text,
                    metadata={
                        "no": item.get("no"),
                        "product": product_code,
                        "source": "QAdataSet",
                        "user_question": keywords,
                        "조합영역": item.get("조합영역"),
                        "facts": facts,
                    },
                ))
        return docs

    def _build_mortgage_qa_docs(self) -> list[IndexedDocument]:
        # kb.mortgage_qa는 JEONSE의 kb.qa/kb.qa_dataset과 별개 파일(Q&A_mortgage_loan.json)이며,
        # 여기서 만든 문서는 self.mortgage_qa_docs에만 담겨 search_qa()에서는 절대 조회되지 않는다.
        docs = []
        for item in self.kb.mortgage_qa.get("questions", []):
            text = " ".join(
                [
                    str(item.get("category") or ""),
                    str(item.get("intent") or ""),
                    str(item.get("user_question") or ""),
                ]
            )
            docs.append(
                IndexedDocument(kind="mortgage_qa", tokens=self.tokens(text), text=text, metadata=dict(item))
            )
        return docs

    def _build_source_docs(self) -> list[IndexedDocument]:
        docs = []
        for product_code, product in self.kb.products.items():
            for step in product.get("flow", {}).get("steps", []):
                bot_message = str(step.get("botMessage") or "")
                if not bot_message:
                    continue
                action_text = self._action_summary(step)
                fields = [
                    product_code,
                    str(step.get("stepId") or ""),
                    str(step.get("section") or ""),
                    str(step.get("type") or ""),
                    str(step.get("stepName") or ""),
                    bot_message,
                    action_text,
                    str(step.get("eligibilityFailReason") or ""),
                    str(step.get("terminalType") or ""),
                    str(step.get("sourceNote") or ""),
                    self._flatten_value(step.get("apiCall")),
                ]
                metadata = {
                    "productCode": product_code,
                    "stepId": step.get("stepId"),
                    "section": step.get("section"),
                    "stepType": step.get("type"),
                    "stepName": step.get("stepName"),
                    "botMessage": bot_message,
                    "actionText": action_text,
                }
                docs.append(IndexedDocument(kind="source", tokens=self.tokens(" ".join(fields)), text=" ".join(fields), metadata=metadata))
        return docs

    def _build_idf(self, docs: list[IndexedDocument]) -> dict[str, float]:
        counts: Counter[str] = Counter()
        for doc in docs:
            counts.update(doc.tokens)
        total = max(len(docs), 1)
        return {token: math.log((total + 1) / (count + 1)) + 1.0 for token, count in counts.items()}

    def _score_doc(self, query_tokens: set[str], doc: IndexedDocument) -> tuple[float, set[str]]:
        overlap = query_tokens & doc.tokens
        if not overlap:
            return 0.0, set()
        weighted = sum(self._idf.get(token, 1.0) for token in overlap)
        norm = math.sqrt(max(len(doc.tokens), 1))
        return weighted / norm, overlap

    def _field_score(self, doc: IndexedDocument, match: dict[str, Any], query_tokens: set[str]) -> float:
        section = str(doc.metadata.get("section") or "")
        text = " ".join([str(doc.metadata.get("botMessage") or ""), str(doc.metadata.get("actionText") or "")])
        score = 0.0
        if str(match.get("category") or "") == "부적합사유" and ("불가능" in text or "이용이 어렵" in text):
            score += 0.4
        if str(match.get("intent") or "") == "시기확인" and ("2주" in text or "10영업일" in text):
            score += 0.35
        if query_tokens & {"계좌", "통장", "입금", "임대인"} and ("계좌" in text or "입금" in text):
            score += 0.35
        if query_tokens & {"시세", "kb시세", "현장조사"} and ("시세" in text or "현장조사" in text):
            score += 0.35
        if section in self._sections_from_match(match, query_tokens):
            score += 0.18
        return score

    def _generic_penalty(self, doc: IndexedDocument, query_tokens: set[str]) -> float:
        text = str(doc.metadata.get("botMessage") or "")
        penalty = 0.0
        if ("부부합산 주택보유수" in text or "주택 수가 무주택이거나 1주택" in text) and not (query_tokens & {"주택보유수", "다주택", "2주택"}):
            penalty += 0.5
        if "적격심사" in text and query_tokens & {"투기", "투기과열", "3억", "초과"}:
            penalty += 0.35
        if "선택해주세요" in text and query_tokens & {"잔금", "계좌", "통장", "시세"}:
            penalty += 0.2
        return penalty

    def _section_allowed(self, section: str | None, match: dict[str, Any], query_tokens: set[str]) -> bool:
        allowed = self._sections_from_match(match, query_tokens)
        return not allowed or section in allowed

    def _sections_from_match(self, match: dict[str, Any], query_tokens: set[str]) -> list[str]:
        intent_sections = {
            "시기확인": ["APPLY"],
            "임대인관련": ["APPLY"],
            "서류확인": ["APPLY", "PRODUCT"],
            "한도산정": ["LIMIT", "CUSTOMER"],
            "금리확인": ["RATE"],
            "기간문의": ["LIMIT"],
            "예외확인": ["HOUSING", "CUSTOMER", "APPLY"],
            "절차문의": ["APPLY", "HOUSING", "PRODUCT"],
        }
        category_sections = {
            "대출대상": ["PRODUCT", "CUSTOMER"],
            "신청조건": ["CUSTOMER", "PRODUCT", "HOUSING", "APPLY"],
            "대출한도": ["LIMIT", "CUSTOMER"],
            "대출금리": ["RATE"],
            "필요서류": ["APPLY", "PRODUCT"],
            "대출기간": ["LIMIT"],
            "유의사항": ["APPLY", "RATE", "HOUSING"],
            "부적합사유": ["CUSTOMER", "HOUSING", "APPLY"],
            "상품비교": ["LIMIT", "PRODUCT", "CUSTOMER", "APPLY"],
            "절차문의": ["APPLY", "PRODUCT"],
        }
        if query_tokens & {"잔금", "10영업일", "계좌", "입금", "임대인"}:
            return ["APPLY"]
        if query_tokens & {"시세", "kb시세", "신축", "빌라", "현장조사"}:
            return ["HOUSING", "CUSTOMER"]
        if query_tokens & {"투기", "투기과열", "3억", "초과"}:
            return ["CUSTOMER", "APPLY"]
        intent = str(match.get("intent") or "")
        if intent in intent_sections:
            return intent_sections[intent]
        return category_sections.get(str(match.get("category") or ""), [])

    def _satisfies_constraints(self, tokens: set[str], plan: dict[str, Any]) -> bool:
        must_include = self.tokens(" ".join(str(item) for item in plan.get("must_include") or []))
        must_not = self.tokens(" ".join(str(item) for item in plan.get("must_not_include") or []))
        if must_include and not (tokens & must_include):
            return False
        if must_not and (tokens & must_not):
            return False
        return True

    def _qa_result(self, doc: IndexedDocument, score: float, overlap: set[str]) -> dict[str, Any]:
        result = dict(doc.metadata)
        result["score"] = round(score, 4)
        result["stage1Score"] = round(score, 4)
        result["retrievalPass"] = "qa_index"
        result["overlap"] = sorted(overlap)
        return result

    def _source_result(self, doc: IndexedDocument, score: float, overlap: set[str], text: str, source_search: str) -> dict[str, Any]:
        return {
            "productCode": doc.metadata.get("productCode"),
            "section": doc.metadata.get("section"),
            "stepId": doc.metadata.get("stepId"),
            "stepType": doc.metadata.get("stepType"),
            "score": round(score, 4),
            "sourceSearch": source_search,
            "overlap": sorted(overlap),
            "text": self._trim(text),
        }

    def _trim(self, text: str) -> str:
        compact = re.sub(r"\s+", " ", text).strip()
        compact = re.split(r"\s+다음은\s+", compact, maxsplit=1)[0].strip()
        compact = re.split(r"\s+대출상담 방법을 선택해주세요", compact, maxsplit=1)[0].strip()
        if len(compact) <= 230:
            return compact
        return compact[:227].rstrip() + "..."

    def _is_multi_product_question(self, message: str) -> bool:
        text = message.lower()
        return any(token in text for token in ("세 상품", "세상품", "모두", "다 안", "다 불가", "전부"))

    def _flatten_value(self, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, dict):
            return " ".join(f"{key} {self._flatten_value(val)}" for key, val in value.items())
        if isinstance(value, list):
            return " ".join(self._flatten_value(item) for item in value)
        return str(value)

    def _action_summary(self, step: dict[str, Any]) -> str:
        action = step.get("userAction") or {}
        if action.get("type") == "confirm":
            return str(action.get("label") or "")
        summaries = []
        for option in action.get("options") or []:
            label = str(option.get("label") or "")
            api_name = str((option.get("apiCall") or {}).get("name") or "")
            if label and api_name:
                summaries.append(f"{label} 선택 시 {api_name}")
            elif label:
                summaries.append(label)
        return " / ".join(summaries)
