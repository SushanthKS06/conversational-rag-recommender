import asyncio
import logging
from typing import List

from app import config
from app.intent import Intent, IntentClassifier, extract_comparison_targets, extract_filters_from_history, extract_constraints_llm
from app.models import ChatResponse, Message
from app.prompt_builder import PromptBuilder
from app.retriever import CatalogRetriever
from app.validator import ResponseValidator, HallucinationError, SchemaValidationError

logger = logging.getLogger(__name__)

INTENT_HINTS = {
    Intent.CLARIFY: "[SYSTEM DIRECTIVE: You must ask ONE clarifying question. Set recommendations to [].]",
    Intent.RECOMMEND: "[SYSTEM DIRECTIVE: You must provide 1-10 recommendations from the catalog context.]",
    Intent.REFINE: "[SYSTEM DIRECTIVE: You must update the shortlist honoring ALL conversation constraints.]",
    Intent.COMPARE: "[SYSTEM DIRECTIVE: You must compare grounded to catalog data only. Set recommendations to [].]",
    Intent.REFUSE: "[SYSTEM DIRECTIVE: You must politely refuse and redirect. Set recommendations to [].]",
    Intent.CONCLUDE: "[SYSTEM DIRECTIVE: You must confirm completion. Set end_of_conversation=true.]",
}


class SHLAgent:
    def __init__(
        self,
        retriever: CatalogRetriever,
        prompt_builder: PromptBuilder,
        llm_client,
        validator: ResponseValidator,
        intent_classifier: IntentClassifier = None
    ):
        self.retriever = retriever
        self.prompt_builder = prompt_builder
        self.llm = llm_client
        self.validator = validator
        self.intent_classifier = intent_classifier or IntentClassifier()
        self.catalog_names = [item["name"] for item in retriever.catalog]

    async def run(self, messages: List[Message]) -> ChatResponse:
        turn_number = len(messages)

        cap_response = self._check_turn_cap(turn_number)
        if cap_response:
            return cap_response

        try:
            intent, constraints = await self._classify_and_extract(messages, turn_number)

            if turn_number == config.MAX_TURNS:
                has_constraints = bool(constraints.get("test_types_included") or constraints.get("remote_required") is not None)
                intent = Intent.CONCLUDE if not has_constraints else Intent.RECOMMEND

            if intent in (Intent.CLARIFY, Intent.REFUSE, Intent.COMPARE, Intent.CONCLUDE):
                filters = {}
            else:
                filters = self._map_constraints_to_filters(constraints)

            query = self.prompt_builder.build_query_from_history(messages, constraints)

            retrieved = await self._retrieve_context(intent, filters, query, messages)

            response = await self._generate_llm_response(messages, retrieved, intent)

            return await self._validate_and_format(response, retrieved, turn_number, messages)

        except asyncio.TimeoutError:
            raise
        except Exception as e:
            logger.error(f"Agent error: {e}", exc_info=True)
            return ChatResponse(
                reply="I encountered an issue processing your request. Please try again.",
                recommendations=[],
                end_of_conversation=False
            )

    def _check_turn_cap(self, turn_number: int) -> ChatResponse | None:
        if turn_number > config.MAX_TURNS:
            return ChatResponse(
                reply="We've reached the maximum number of turns. Please start a new conversation if you need more help.",
                recommendations=[],
                end_of_conversation=True
            )
        return None

    async def _classify_and_extract(self, messages: List[Message], turn_number: int) -> tuple:
        try:
            intent_result = self.intent_classifier.classify_intent(messages, turn_number)

            user_messages = [m for m in messages if m.role == "user"]
            if len(user_messages) > 2:
                constraints_result = await extract_constraints_llm(messages, self.llm)
            else:
                constraints_result = extract_filters_from_history(messages)

            return intent_result, constraints_result
        except Exception as e:
            logger.error(f"Classification/extraction failed: {e}")
            return Intent.RECOMMEND, {
                "test_types_included": [],
                "test_types_excluded": [],
                "remote_required": None,
                "adaptive_required": None,
                "role": None,
                "domain": None
            }

    def _map_constraints_to_filters(self, constraints: dict) -> dict:
        return {
            "test_types": constraints.get("test_types_included", []),
            "test_types_excluded": constraints.get("test_types_excluded", []),
            "remote_testing": constraints.get("remote_required"),
            "adaptive": constraints.get("adaptive_required"),
            "max_duration_minutes": constraints.get("max_duration_minutes"),
            "languages": constraints.get("languages", [])
        }

    async def _retrieve_context(self, intent: Intent, filters: dict, query: str, messages: List[Message]) -> List[dict]:
        if intent == Intent.REFUSE:
            return []

        if intent == Intent.COMPARE:
            names = await asyncio.to_thread(
                extract_comparison_targets, messages[-1].content, self.catalog_names
            )

            semantic_results = await asyncio.to_thread(
                self.retriever.retrieve, query, {}, 6
            )

            if len(names) >= 2:
                name_results = await asyncio.to_thread(self.retriever.retrieve_by_names, names)
                seen_urls = {r["url"] for r in name_results}
                for item in semantic_results:
                    if item["url"] not in seen_urls:
                        name_results.append(item)
                        seen_urls.add(item["url"])
                return name_results
            else:
                return semantic_results

        if intent == Intent.REFINE:
            return await asyncio.to_thread(
                self.retriever.retrieve, query, filters, config.RETRIEVAL_TOP_K + 5
            )

        try:
            async with asyncio.timeout(config.REQUEST_TIMEOUT):
                return await asyncio.to_thread(
                    self.retriever.retrieve, query, filters, config.RETRIEVAL_TOP_K
                )
        except asyncio.TimeoutError:
            logger.error("Retrieval timeout")
            return []

    async def _generate_llm_response(
        self,
        messages: List[Message],
        retrieved: List[dict],
        intent: Intent,
        retry_error: str = None,
        retry_count: int = 0
    ) -> ChatResponse:
        if retry_count > 2:
            return self._fallback_response("Multiple validation failures.")

        system_prompt = self.prompt_builder.build_system_prompt(retrieved)
        llm_messages = self.prompt_builder.build_messages(messages, system_prompt)

        hint = INTENT_HINTS.get(intent, "")
        if hint:
            for msg in reversed(llm_messages):
                if msg["role"] == "user":
                    msg["content"] += f"\n\n{hint}"
                    break

        if retry_error:
            llm_messages.append({
                "role": "user",
                "content": f"Validation Error: {retry_error}\n\nYou must only select from the provided catalog context. Fix the errors and try again."
            })

        try:
            async with asyncio.timeout(config.REQUEST_TIMEOUT):
                raw_response = await self.llm.complete(llm_messages)
        except asyncio.TimeoutError:
            logger.error("LLM timeout during response generation")
            return self._fallback_response("LLM timeout")

        response = self.validator.parse_llm_output(raw_response)
        return response

    async def _validate_and_format(
        self,
        response: ChatResponse,
        retrieved: List[dict],
        turn_number: int,
        messages: List[Message],
        retry_count: int = 0
    ) -> ChatResponse:
        try:
            return self.validator.validate(response, retrieved, turn_number, messages)
        except (HallucinationError, SchemaValidationError) as e:
            logger.warning(f"Validation error, retrying: {e}")
            if retry_count < 3:
                retry_error = str(e)
                return await self._generate_llm_response(messages, retrieved, Intent.RECOMMEND, retry_error, retry_count + 1)
            return self._fallback_response(str(e))

    def _fallback_response(self, error: str) -> ChatResponse:
        return ChatResponse(
            reply="I encountered an issue generating recommendations. Please try a more specific request or start a new conversation.",
            recommendations=[],
            end_of_conversation=False
        )
