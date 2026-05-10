import pytest
from app.validator import ResponseValidator
from app.models import ChatResponse, Recommendation


class MockRetriever:
    def __init__(self, urls):
        self.url_allowlist = urls
        self.catalog = [{"name": f"Test {i}", "url": f"https://www.shl.com/test{i}"} for i in range(1, 3)]

    def find_url_by_name(self, name):
        for item in self.catalog:
            if item["name"] == name:
                return item["url"]
        return None


@pytest.fixture
def validator():
    urls = {"https://www.shl.com/test1", "https://www.shl.com/test2"}
    return ResponseValidator(MockRetriever(urls))


def test_valid_url_passes(validator):
    response = ChatResponse(
        reply="Test",
        recommendations=[
            Recommendation(name="Test 1", url="https://www.shl.com/test1", test_type="A")
        ]
    )
    validated = validator._validate_urls(response)
    assert len(validated.recommendations) == 1


def test_invalid_url_removed(validator):
    response = ChatResponse(
        reply="Test",
        recommendations=[
            Recommendation(name="Test 1", url="https://www.shl.com/test1", test_type="A"),
            Recommendation(name="Test 2", url="https://www.shl.com/test2", test_type="A")
        ]
    )
    validated = validator._validate_urls(response)
    assert len(validated.recommendations) == 2


def test_clamp_to_10_recommendations(validator):
    recommendations = [
        Recommendation(name=f"Test {i}", url=f"https://www.shl.com/test{i}", test_type="A")
        for i in range(15)
    ]
    response = ChatResponse(reply="Test", recommendations=recommendations)
    validated = validator._clamp_recommendations(response)
    assert len(validated.recommendations) == 10


def test_turn_cap_enforced(validator):
    response = ChatResponse(reply="Test", recommendations=[], end_of_conversation=False)
    validated = validator._enforce_turn_cap(response, 8)
    assert validated.end_of_conversation == True


def test_reply_validation(validator):
    response = ChatResponse(reply="x", recommendations=[])
    validated = validator._validate_reply(response)
    assert len(validated.reply) > 5


def test_parse_llm_output_json(validator):
    raw = '{"reply": "Here you go", "recommendations": [], "end_of_conversation": false}'
    response = validator.parse_llm_output(raw)
    assert response.reply == "Here you go"
    assert response.end_of_conversation == False


def test_parse_llm_output_markdown(validator):
    raw = '''```json
{"reply": "Here you go", "recommendations": [], "end_of_conversation": false}
```'''
    response = validator.parse_llm_output(raw)
    assert response.reply == "Here you go"


def test_parse_llm_output_fallback(validator):
    raw = "This is not JSON at all"
    response = validator.parse_llm_output(raw)
    assert response.reply is not None
    assert len(response.reply) > 0
