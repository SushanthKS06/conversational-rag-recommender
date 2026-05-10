from typing import List, Literal
from pydantic import BaseModel, Field, field_validator


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    messages: List[Message] = Field(..., min_length=1, max_length=16)

    @field_validator("messages")
    @classmethod
    def must_start_with_user(cls, v):
        if v[0].role != "user":
            raise ValueError("First message must be from user")
        return v


class Recommendation(BaseModel):
    name: str
    url: str = Field(..., pattern=r"^https://www\.shl\.com/.*", description="Must be a valid SHL catalog URL")
    test_type: str


class ChatResponse(BaseModel):
    reply: str = Field(..., min_length=1)
    recommendations: List[Recommendation] = Field(default_factory=list)
    end_of_conversation: bool = False

    @field_validator("recommendations")
    @classmethod
    def clamp_recommendations(cls, v):
        if len(v) > 10:
            return v[:10]
        return v


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
