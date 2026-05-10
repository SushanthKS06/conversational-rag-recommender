import pytest
from app.models import Message, ChatResponse
from app.intent import classify_intent, Intent
from app.validator import ResponseValidator
from app import config


class MockRetriever:
    def __init__(self):
        self.url_allowlist = {"https://www.shl.com/test1", "https://www.shl.com/test2"}
        self.catalog = [
            {"name": "Test 1", "url": "https://www.shl.com/test1"},
            {"name": "Test 2", "url": "https://www.shl.com/test2"}
        ]

    def find_url_by_name(self, name):
        for item in self.catalog:
            if item["name"] == name:
                return item["url"]
        return None


def test_turn_limit_reached():
    messages = [Message(role="user", content=f"Message {i}") for i in range(10)]
    intent = classify_intent(messages, 10)
    assert intent == Intent.RECOMMEND


def test_must_recommend_by_turn_6():
    messages = [
        Message(role="user", content="Help"),
        Message(role="assistant", content='{"reply":"...","recommendations":[],"end_of_conversation":false}'),
        Message(role="user", content="More"),
        Message(role="assistant", content='{"reply":"...","recommendations":[],"end_of_conversation":false}'),
        Message(role="user", content="Again"),
        Message(role="assistant", content='{"reply":"...","recommendations":[],"end_of_conversation":false}'),
    ]
    intent = classify_intent(messages, 6)
    assert intent == Intent.RECOMMEND


def test_max_turns_constant():
    assert config.MAX_TURNS == 8


def test_turn_cap_forces_recommend_at_turn_7():
    messages = [
        Message(role="user", content="I need help"),
        Message(role="assistant", content='{"reply":"What role?","recommendations":[],"end_of_conversation":false}'),
        Message(role="user", content="Software engineer"),
        Message(role="assistant", content='{"reply":"Clarifying","recommendations":[],"end_of_conversation":false}'),
        Message(role="user", content="For hiring"),
        Message(role="assistant", content='{"reply":"More info","recommendations":[],"end_of_conversation":false}'),
        Message(role="user", content="Mid-level"),
    ]
    intent = classify_intent(messages, 7)
    assert intent == Intent.RECOMMEND


def test_turn_cap_forces_recommend_at_turn_8():
    messages = [
        Message(role="user", content="I need help"),
        Message(role="assistant", content='{"reply":"What role?","recommendations":[],"end_of_conversation":false}'),
        Message(role="user", content="Software engineer"),
        Message(role="assistant", content='{"reply":"Clarifying","recommendations":[],"end_of_conversation":false}'),
        Message(role="user", content="For hiring"),
        Message(role="assistant", content='{"reply":"More info","recommendations":[],"end_of_conversation":false}'),
        Message(role="user", content="Mid-level"),
        Message(role="assistant", content='{"reply":"Clarifying","recommendations":[],"end_of_conversation":false}'),
    ]
    intent = classify_intent(messages, 8)
    assert intent == Intent.RECOMMEND


def test_turn_cap_exceeds_max_turns():
    messages = [Message(role="user", content=f"Message {i}") for i in range(9)]
    intent = classify_intent(messages, 9)
    assert intent == Intent.RECOMMEND


def test_validator_enforces_turn_cap():
    validator = ResponseValidator(MockRetriever())
    response = ChatResponse(
        reply="Test response",
        recommendations=[],
        end_of_conversation=False
    )
    validated = validator._enforce_turn_cap(response, 8)
    assert validated.end_of_conversation == True


def test_validator_does_not_force_eoc_before_turn_8():
    validator = ResponseValidator(MockRetriever())
    response = ChatResponse(
        reply="Test response",
        recommendations=[],
        end_of_conversation=False
    )
    validated = validator._enforce_turn_cap(response, 5)
    assert validated.end_of_conversation == False


def test_validator_preserves_eoc_if_already_set():
    validator = ResponseValidator(MockRetriever())
    response = ChatResponse(
        reply="Test response",
        recommendations=[],
        end_of_conversation=True
    )
    validated = validator._enforce_turn_cap(response, 5)
    assert validated.end_of_conversation == True


def test_turn_8_forces_eoc_regardless_of_recommendations():
    """At turn 8, conversation MUST end regardless of recommendations (hard turn cap)."""
    validator = ResponseValidator(MockRetriever())
    from app.models import Recommendation
    response = ChatResponse(
        reply="Here are recommendations",
        recommendations=[Recommendation(name="Test 1", url="https://www.shl.com/test1", test_type="A")],
        end_of_conversation=False
    )
    validated = validator._enforce_turn_cap(response, 8)
    assert validated.end_of_conversation == True


def test_turn_count_includes_all_messages():
    messages = []
    for i in range(8):
        role = "user" if i % 2 == 0 else "assistant"
        messages.append(Message(role=role, content=f"Message {i}"))
    assert len(messages) == 8
    assert len(messages) == config.MAX_TURNS
