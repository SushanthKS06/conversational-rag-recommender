import pytest

from app.models import Message, ChatRequest, ChatResponse, Recommendation


def test_message_model():
    msg = Message(role="user", content="Hello")
    assert msg.role == "user"
    assert msg.content == "Hello"


def test_chat_request_validation():
    request = ChatRequest(messages=[Message(role="user", content="Test")])
    assert len(request.messages) == 1


def test_chat_request_must_start_with_user():
    with pytest.raises(ValueError):
        ChatRequest(messages=[Message(role="assistant", content="Hi")])


def test_recommendation_model():
    rec = Recommendation(
        name="Test",
        url="https://www.shl.com/test",
        test_type="A"
    )
    assert rec.name == "Test"
    assert rec.test_type == "A"


def test_recommendation_url_pattern():
    rec = Recommendation(
        name="Test",
        url="https://www.shl.com/test",
        test_type="A"
    )
    assert rec.url.startswith("https://www.shl.com/")


def test_recommendation_invalid_url():
    with pytest.raises(Exception):
        Recommendation(
            name="Test",
            url="https://invalid.com/test",
            test_type="A"
        )


def test_chat_response_defaults():
    response = ChatResponse(reply="Hello")
    assert response.recommendations == []
    assert response.end_of_conversation == False


def test_chat_response_clamp_recommendations():
    recommendations = [
        Recommendation(name=f"Test {i}", url=f"https://www.shl.com/test{i}", test_type="A")
        for i in range(15)
    ]
    response = ChatResponse(
        reply="Test",
        recommendations=recommendations,
        end_of_conversation=False
    )
    assert len(response.recommendations) == 10


def test_health_response():
    from app.models import HealthResponse
    health = HealthResponse()
    assert health.status == "ok"
