import pytest
import asyncio
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.retriever import CatalogRetriever
from app.prompt_builder import PromptBuilder, load_system_prompt
from app.llm_client import build_llm_client, MockLLMClient
from app.validator import ResponseValidator
from app.intent import IntentClassifier
from app.agent import SHLAgent
from app import config


@pytest.fixture(scope="session")
def event_loop():
    """Create event loop for async tests."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="session")
def retriever():
    """Load catalog retriever once for all tests."""
    return CatalogRetriever()


@pytest.fixture(scope="session")
def prompt_builder():
    """Load prompt builder once for all tests."""
    return PromptBuilder(load_system_prompt())


def _get_llm_client():
    """Get LLM client - uses mock if no API key available."""
    api_key = config.LLM_API_KEY
    if not api_key or api_key == "your_groq_api_key_here":
        return MockLLMClient()
    return build_llm_client()


@pytest.fixture(scope="session")
def llm_client():
    """Build LLM client - uses mock if no API key available."""
    return _get_llm_client()


@pytest.fixture(scope="session")
def validator(retriever):
    """Build validator once for all tests."""
    return ResponseValidator(retriever)


@pytest.fixture(scope="session")
def intent_classifier():
    """Build intent classifier once for all tests."""
    return IntentClassifier()


@pytest.fixture(scope="session")
def agent(retriever, prompt_builder, llm_client, validator, intent_classifier):
    """Build agent once for all tests."""
    return SHLAgent(
        retriever,
        prompt_builder,
        llm_client,
        validator,
        intent_classifier
    )
