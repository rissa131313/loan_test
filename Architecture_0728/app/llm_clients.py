from __future__ import annotations

import os
from abc import ABC, abstractmethod


def _load_dotenv_if_available() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


class LLMClient(ABC):
    @abstractmethod
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        raise NotImplementedError


class MockLLMClient(LLMClient):
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        return "mock"


class GemmaClient(LLMClient):
    def __init__(self, model_id: str | None = None):
        _load_dotenv_if_available()
        from google import genai
        from google.genai import types

        self._types = types
        self.model_id = model_id or os.getenv("GEMMA_MODEL", "models/gemma-4-31b-it")
        self.client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.models.generate_content(
            model=self.model_id,
            contents=user_prompt,
            config=self._types.GenerateContentConfig(system_instruction=system_prompt),
        )
        return response.text or ""


class OpenAICompatibleClient(LLMClient):
    def __init__(self, model_id: str | None = None):
        _load_dotenv_if_available()
        import httpx

        self.httpx = httpx
        self.api_key = os.environ["OPENAI_API_KEY"]
        self.model_id = model_id or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        response = self.httpx.post(
            f"{self.base_url}/responses",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model_id,
                "input": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=60,
        )
        if response.status_code < 400:
            data = response.json()
            if data.get("output_text"):
                return data["output_text"]
            texts = []
            for item in data.get("output", []):
                for content in item.get("content", []):
                    if content.get("text"):
                        texts.append(content["text"])
            return "\n".join(texts)

        response = self.httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model_id,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]


class GPTOSSClient(LLMClient):
    def __init__(self, model_id: str | None = None):
        _load_dotenv_if_available()
        import httpx

        self.httpx = httpx
        self.model_id = model_id or os.getenv("GPT_OSS_MODEL", "gpt-oss-120b")
        self.base_url = os.getenv("GPT_OSS_BASE_URL", "http://10.250.107.1:8009/v1")
        self.api_key = os.getenv("GPT_OSS_API_KEY", "local")

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        response = self.httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model_id,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0,
            },
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]


class QwenClient(LLMClient):
    def __init__(self, model_id: str | None = None):
        _load_dotenv_if_available()
        import httpx

        self.httpx = httpx
        self.model_id = model_id or os.getenv("QWEN_MODEL", "Qwen3.6-27B-FP8")
        self.base_url = os.getenv("QWEN_BASE_URL", "http://10.250.107.1:8012/v1")
        self.api_key = os.getenv("QWEN_API_KEY", "local")

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        response = self.httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model_id,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0,
            },
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]


def build_llm_client(provider: str) -> LLMClient:
    provider = provider.lower()
    if provider == "gemma":
        return GemmaClient()
    if provider in {"openai", "gpt"}:
        return OpenAICompatibleClient()
    if provider in {"gpt-oss", "gpt_oss", "gpt-oss-120b"}:
        return GPTOSSClient()
    if provider in {"qwen", "qwen3.6-27b-fp8", "qwen3-27b"}:
        return QwenClient()
    return MockLLMClient()
