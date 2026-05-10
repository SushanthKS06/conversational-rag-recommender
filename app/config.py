import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR: Path = Path(__file__).parent.parent.resolve()

LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "groq").lower()

def get_api_key(provider: str) -> str:
    if provider == "groq": return os.getenv("GROQ_API_KEY", "")
    if provider == "anthropic": return os.getenv("ANTHROPIC_API_KEY", "")
    if provider == "gemini": return os.getenv("GEMINI_API_KEY", "")
    return ""

LLM_API_KEY: str = get_api_key(LLM_PROVIDER)

LLM_MODEL: str = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")

EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

CATALOG_PATH: Path = BASE_DIR / "catalog" / "catalog.json"
FAISS_INDEX_PATH: Path = BASE_DIR / "catalog" / "faiss_index"

MAX_TURNS: int = 8
MIN_RECOMMENDATIONS: int = 1
MAX_RECOMMENDATIONS: int = 10
RETRIEVAL_TOP_K: int = 15

REQUEST_TIMEOUT: int = 25
LLM_MAX_TOKENS: int = 1024
LLM_TEMPERATURE: float = 0.1

LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")


