import json
import pickle
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


CATALOG_PATH = Path("catalog/catalog.json")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
FAISS_INDEX_PATH = Path("catalog/faiss_index")


def load_catalog() -> list:
    with open(CATALOG_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("items", data)


ROLE_KEYWORDS = {
    "software": ["developer", "engineer", "programmer", "coder", "software", "tech"],
    "data": ["data scientist", "data analyst", "analytics", "machine learning", "ml", "ai"],
    "sales": ["sales", "account executive", "representative", "bd", "business development"],
    "finance": ["finance", "accountant", "financial analyst", "cfo", "banking", "accounting"],
    "hr": ["hr", "human resources", "recruiter", "talent", "people"],
    "leadership": ["manager", "director", "vp", "executive", "leader", "head of", "chief"],
    "graduate": ["graduate", "entry level", "junior", "trainee", "new hire", "campus"],
    "technical": ["technical", "it", "support", "sysadmin", "devops", "security"],
    "customer": ["customer service", "call center", "support", "client", "service"],
    "personality": ["personality", "behavior", "culture", "fit", "motivation", "mqm", "opq"],
    "cognitive": ["cognitive", "ability", "iq", "aptitude", "reasoning", "g+", "verify"],
}


def build_embedding_text(item: dict) -> str:
    name = item.get("name", "")
    description = item.get("description", "")
    test_type = item.get("test_type", "A")
    job_levels = item.get("job_levels", [])
    languages = item.get("languages", [])

    text = f"Name: {name}. Description: {description}. Test type: {test_type}."

    text += f" Job roles: {name.lower()}"
    for role, keywords in ROLE_KEYWORDS.items():
        if any(kw in name.lower() or kw in description.lower() for kw in keywords):
            text += f" {role}"

    if job_levels:
        text += f" Suitable for: {', '.join(job_levels)}."
    if languages:
        text += f" Available in: {', '.join(languages)}."

    return text


def main():
    print(f"Loading catalog from {CATALOG_PATH}")
    catalog = load_catalog()
    print(f"Loaded {len(catalog)} catalog items")

    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Building embeddings...")
    texts = [build_embedding_text(item) for item in catalog]
    embeddings = model.encode(texts, normalize_embeddings=True)
    
    print(f"Embeddings shape: {embeddings.shape}")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings.astype("float32"))

    FAISS_INDEX_PATH.mkdir(parents=True, exist_ok=True)
    index_path = FAISS_INDEX_PATH / "index.faiss"
    meta_path = FAISS_INDEX_PATH / "index.pkl"

    faiss.write_index(index, str(index_path))
    with open(meta_path, "wb") as f:
        pickle.dump(catalog, f)

    print(f"Embedded {len(catalog)} items, index saved to {FAISS_INDEX_PATH}")
    print(f"  - Index: {index_path}")
    print(f"  - Metadata: {meta_path}")


if __name__ == "__main__":
    main()
