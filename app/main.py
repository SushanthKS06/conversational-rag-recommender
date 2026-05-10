import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app import config
from app.agent import SHLAgent
from app.intent import IntentClassifier
from app.llm_client import build_llm_client
from app.models import ChatRequest, ChatResponse, HealthResponse
from app.prompt_builder import PromptBuilder, load_system_prompt
from app.retriever import CatalogRetriever
from app.validator import ResponseValidator

logging.basicConfig(level=config.LOG_LEVEL)
logger = logging.getLogger(__name__)

retriever: CatalogRetriever = None
agent: SHLAgent = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global retriever, agent
    
    def load_dependencies():
        retriever_instance = CatalogRetriever()
        prompt_builder_instance = PromptBuilder(load_system_prompt())
        llm_instance = build_llm_client()
        validator_instance = ResponseValidator(retriever_instance)
        intent_classifier_instance = IntentClassifier()
        agent_instance = SHLAgent(
            retriever_instance,
            prompt_builder_instance,
            llm_instance,
            validator_instance,
            intent_classifier_instance
        )
        return retriever_instance, agent_instance
    
    try:
        retriever, agent = await asyncio.to_thread(load_dependencies)
        print(f"[STARTUP] Catalog loaded: {len(retriever.catalog)} items")
    except Exception as e:
        logger.error(f"Startup error: {e}", exc_info=True)
        raise
    
    yield


app = FastAPI(title="SHL Assessment Recommender", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"])


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse()


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    if agent is None:
        raise HTTPException(status_code=503, detail="Service not initialized")

    try:
        response = await agent.run(request.messages)
        return response
    except asyncio.TimeoutError:
        logger.error("Request timeout in /chat endpoint")
        raise HTTPException(status_code=504, detail="Request timed out")
    except Exception as e:
        logger.error(f"Agent error: {e}", exc_info=True)
        return ChatResponse(
            reply="I encountered an issue. Could you rephrase your request?",
            recommendations=[],
            end_of_conversation=False
        )
