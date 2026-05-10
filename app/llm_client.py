from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any

import asyncio
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type

from groq import AsyncGroq
import google.genai as genai

from app import config


class RateLimitError(Exception):
    pass


class LLMClient(ABC):
    @abstractmethod
    async def complete(self, messages: List[dict], schema: Optional[Dict[str, Any]] = None) -> str:
        pass


def _is_rate_limit_error(exception: Exception) -> bool:
    error_str = str(exception).lower()
    return "rate_limit" in error_str or "429" in error_str or "too many requests" in error_str


class GroqClient(LLMClient):
    def __init__(self):
        self.client = AsyncGroq(api_key=config.LLM_API_KEY)

    @retry(
        wait=wait_exponential(multiplier=1, min=2, max=10),
        stop=stop_after_attempt(3),
        retry=retry_if_exception_type(RateLimitError),
        reraise=True
    )
    async def complete(self, messages: List[dict], schema: Optional[Dict[str, Any]] = None) -> str:
        try:
            response_format = {"type": "json_object"}

            if schema:
                response_format["schema"] = schema

            response = await self.client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=messages,
                max_tokens=config.LLM_MAX_TOKENS,
                temperature=0.1,
                response_format=response_format
            )
            return response.choices[0].message.content
        except Exception as e:
            if _is_rate_limit_error(e):
                raise RateLimitError(str(e)) from e
            raise


class AnthropicClient(LLMClient):
    def __init__(self):
        import anthropic
        self.client = anthropic.AsyncAnthropic(api_key=config.LLM_API_KEY)

    async def complete(self, messages: List[dict], schema: Optional[Dict[str, Any]] = None) -> str:
        system_msg = ""
        filtered_messages = []

        for msg in messages:
            if msg["role"] == "system":
                system_msg = msg["content"]
            else:
                filtered_messages.append(msg)

        system_with_constraint = system_msg
        if schema:
            schema_str = """
IMPORTANT: You MUST respond with valid JSON matching this exact schema:
{schema}
""".format(schema=str(schema))
            system_with_constraint = system_msg + schema_str

        system_with_constraint += "\n\nRespond ONLY with valid JSON. No conversational filler."

        response = await self.client.messages.create(
            model="claude-haiku-4-5-2025-01-15",
            system=system_with_constraint,
            messages=filtered_messages,
            max_tokens=config.LLM_MAX_TOKENS,
            temperature=config.LLM_TEMPERATURE,
            extra_headers={"anthropic-beta": "json-mode-2025-01-01"}
        )

        raw_response = response.content[0].text

        cleaned = raw_response.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        elif cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]

        return cleaned.strip()


class GeminiClient(LLMClient):
    def __init__(self):
        self.client = genai.Client(api_key=config.LLM_API_KEY)
        self.model = self.client.generative_model(
            model="gemini-2.0-flash",
            system_instruction=""
        )

    async def complete(self, messages: List[dict], schema: Optional[Dict[str, Any]] = None) -> str:
        system_msg = next((m["content"] for m in messages if m["role"] == "system"), "")
        history = [{"role": "user" if m["role"] == "user" else "model",
                    "parts": [m["content"]]}
                   for m in messages if m["role"] != "system"]
        
        self.model.system_instruction = system_msg
        
        generation_config = {
            "temperature": config.LLM_TEMPERATURE,
            "response_mime_type": "application/json",
        }
        
        response = await self.model.generate_content_async(
            history,
            generation_config=generation_config
        )

        return response.text


class MockLLMClient(LLMClient):
    """Mock LLM client for testing without API key."""

    def __init__(self, responses: dict = None):
        self.responses = responses or {}
        self.call_count = 0

    async def complete(self, messages: List[dict], schema: Optional[Dict[str, Any]] = None) -> str:
        self.call_count += 1
        last_msg = messages[-1]["content"] if messages else ""

        if "clarify" in last_msg.lower() or "need more" in last_msg.lower():
            return '{"reply": "What specific role and seniority level are you hiring for?", "recommendations": [], "end_of_conversation": false}'

        if "compare" in last_msg.lower() or "difference" in last_msg.lower():
            return '{"reply": "OPQ32 is a personality assessment measuring workplace behavior, while Verify G+ is a cognitive ability test measuring numerical and verbal reasoning.", "recommendations": [], "end_of_conversation": false}'

        if "refuse" in last_msg.lower() or "salary" in last_msg.lower() or "ignore" in last_msg.lower():
            return '{"reply": "I am focused on helping you find the right SHL assessments. I cannot advise on salary benchmarks. What role are you hiring for?", "recommendations": [], "end_of_conversation": false}'

        if "thanks" in last_msg.lower() or "perfect" in last_msg.lower() or "done" in last_msg.lower():
            return '{"reply": "You\'re welcome! Best of luck with your hiring.", "recommendations": [], "end_of_conversation": true}'

        return '{"reply": "Here are some recommendations for your hiring needs.", "recommendations": [{"name": "Verify G+", "url": "https://www.shl.com/solutions/products/verify-g/", "test_type": "A"}], "end_of_conversation": false}'


def build_llm_client() -> LLMClient:
    provider = config.LLM_PROVIDER.lower()

    if provider == "groq":
        return GroqClient()
    elif provider == "anthropic":
        return AnthropicClient()
    elif provider == "gemini":
        return GeminiClient()
    elif provider == "mock":
        return MockLLMClient()
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")
