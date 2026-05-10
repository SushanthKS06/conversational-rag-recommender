import json
import re
from typing import List

from app import config
from app.models import ChatResponse, Message, Recommendation


class HallucinationError(Exception):
    pass


class SchemaValidationError(Exception):
    pass


class ResponseValidator:
    def __init__(self, retriever):
        self.retriever = retriever
        self.url_allowlist = retriever.url_allowlist

    def validate(
        self,
        response: ChatResponse,
        retrieved_items: List[dict],
        turn_number: int,
        messages: List[Message] = None
    ) -> ChatResponse:
        response = self._validate_urls(response)
        response = self._clamp_recommendations(response)
        response = self._enforce_turn_cap(response, turn_number)
        response = self._validate_early_recommendation(response, turn_number, messages)
        response = self._validate_reply(response)
        
        return response

    def _validate_urls(self, response: ChatResponse) -> ChatResponse:
        invalid_urls = []
        valid_recommendations = []
        
        for rec in response.recommendations:
            if rec.url in self.url_allowlist:
                valid_recommendations.append(rec)
            else:
                correct_url = self.retriever.find_url_by_name(rec.name)
                if correct_url:
                    rec.url = correct_url
                    valid_recommendations.append(rec)
                else:
                    invalid_urls.append(rec.url)
        
        if invalid_urls:
            raise HallucinationError(
                f"Hallucinated URLs detected: {invalid_urls}. "
                f"You must only select from the provided catalog context. "
                f"Try again using only valid URLs from the catalog."
            )
        
        response.recommendations = valid_recommendations
        return response

    def _clamp_recommendations(self, response: ChatResponse) -> ChatResponse:
        if len(response.recommendations) > config.MAX_RECOMMENDATIONS:
            response.recommendations = response.recommendations[:config.MAX_RECOMMENDATIONS]
        return response

    def _enforce_turn_cap(self, response: ChatResponse, turn_number: int) -> ChatResponse:
        if turn_number >= config.MAX_TURNS and not response.end_of_conversation:
            response.end_of_conversation = True
            if len(response.recommendations) == 0:
                response.reply = "I've provided the best recommendations I can based on our conversation. If you need more specific help, please start a new conversation."
        return response

    def _validate_early_recommendation(
        self,
        response: ChatResponse,
        turn_number: int,
        messages: List[Message]
    ) -> ChatResponse:
        if turn_number == 1 and len(response.recommendations) > 0:
            if messages and len(messages) > 0:
                last_msg = messages[-1].content
                from app.intent import IntentClassifier
                classifier = IntentClassifier()
                if not classifier._has_sufficient_context(last_msg.lower()):
                    response.recommendations = []
        return response
    
    def _is_vague_first_message(self, text: str) -> bool:
        if not text or len(text) < 15:
            return True
        
        text_lower = text.lower()
        VAGUE_INDICATORS = [
            r"(?i)\bi need (an? )?assessment\b",
            r"(?i)\bhelp me find\b",
            r"(?i)\blooking for\b",
            r"(?i)\bany good tests\b",
            r"(?i)\bshow me options\b",
            r"(?i)\bwhat do you have\b",
            r"(?i)\brecommend something\b",
            r"(?i)\bneed to assess\b",
        ]
        
        for pattern in VAGUE_INDICATORS:
            if re.match(pattern, text_lower):
                return True
        
        return False

    def _validate_reply(self, response: ChatResponse) -> ChatResponse:
        if not response.reply or len(response.reply.strip()) < 5:
            response.reply = "I need a bit more information. What role are you hiring for?"
        return response

    def parse_llm_output(self, raw: str) -> ChatResponse:
        cleaned = raw.strip()
        
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        elif cleaned.startswith("```"):
            cleaned = cleaned[3:]
        
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        
        cleaned = cleaned.strip()
        
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            try:
                from json_repair import repair_json
                repaired = repair_json(cleaned, return_objects=True)
                if isinstance(repaired, dict):
                    data = repaired
                else:
                    data = json.loads(repaired) if isinstance(repaired, str) else {}
            except Exception:
                return self._fallback_response(raw)
        
        recommendations = []
        if "recommendations" in data and isinstance(data["recommendations"], list):
            for rec in data["recommendations"]:
                if isinstance(rec, dict):
                    recommendations.append(Recommendation(
                        name=rec.get("name", ""),
                        url=rec.get("url", ""),
                        test_type=rec.get("test_type", "A")
                    ))
        
        return ChatResponse(
            reply=data.get("reply", "I need more information to help you."),
            recommendations=recommendations,
            end_of_conversation=data.get("end_of_conversation", False)
        )

    def _fallback_response(self, raw: str) -> ChatResponse:
        try:
            reply_match = re.search(r'"reply"\s*:\s*"(.*?)"(?=\s*(?:,|,"recommendations"|\n\s*\}))', raw, re.DOTALL)
            if reply_match:
                reply = reply_match.group(1).replace('\\"', '"').replace('\\n', '\n')
            else:
                reply = "I need more information to help you."
        except Exception:
            reply = "I need more information to help you."
        
        eoc_match = re.search(r'"end_of_conversation"\s*:\s*(true|false)', raw, re.IGNORECASE)
        eoc = eoc_match.group(1).lower() == "true" if eoc_match else False
        
        return ChatResponse(
            reply=reply,
            recommendations=[],
            end_of_conversation=eoc
        )
