import json
import logging
import pickle
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Set

import faiss
import numpy as np
from rapidfuzz import process
from sentence_transformers import SentenceTransformer

from app import config

logger = logging.getLogger(__name__)


def load_catalog() -> List[dict]:
    with open(config.CATALOG_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("items", data)


def load_metadata() -> List[dict]:
    meta_path = config.FAISS_INDEX_PATH / "index.pkl"
    with open(meta_path, "rb") as f:
        return pickle.load(f)


def load_faiss_index() -> faiss.Index:
    index_path = config.FAISS_INDEX_PATH / "index.faiss"
    return faiss.read_index(str(index_path))


class CatalogRetriever:
    def __init__(self):
        self.catalog: List[dict] = load_catalog()
        self.metadata: List[dict] = load_metadata()
        self.index: faiss.Index = load_faiss_index()
        self.model: SentenceTransformer = SentenceTransformer(config.EMBEDDING_MODEL)
        self.url_allowlist: Set[str] = {item["url"] for item in self.catalog}
        logger.info(f"Retriever initialized with {len(self.catalog)} catalog items, FAISS index dimension: {self.index.d}")

    def retrieve(
        self,
        query: str,
        filters: Optional[Dict] = None,
        top_k: int = None
    ) -> List[dict]:
        if top_k is None:
            top_k = config.RETRIEVAL_TOP_K

        logger.info(f"Retrieving: query='{query[:50]}...' filters={filters} top_k={top_k}")

        if not query:
            filtered_items = []
            for idx, item in enumerate(self.metadata):
                if filters is None or self._passes_filters(item, filters):
                    filtered_items.append((idx, item))

            results = []
            for _, item in filtered_items[:top_k]:
                result = item.copy()
                result["_score"] = 1.0
                results.append(result)
            logger.info(f"Empty query: returning {len(results)} filtered items")
            return results

        query_embedding = self.model.encode([query], normalize_embeddings=True)
        query_embedding = query_embedding.astype("float32")

        distances, indices = self.index.search(query_embedding, self.index.ntotal)

        scored_results = self._apply_filters(indices, distances, filters)

        scored_results.sort(key=lambda x: x[0], reverse=True)
        results = [item for _, item in scored_results[:top_k]]
        logger.info(f"Semantic search: returned {len(results)} items")
        return results

    def _apply_filters(self, indices, distances, filters):
        scored_results = []
        for i, idx in enumerate(indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            item = self.metadata[idx]
            if self._passes_filters(item, filters):
                score = float(distances[0][i])
                result = item.copy()
                result["_score"] = score
                scored_results.append((score, result))
        return scored_results

    def _passes_filters(self, item: dict, filters: dict) -> bool:
        if not filters:
            return True
        if "test_types" in filters and filters["test_types"]:
            if item.get("test_type") not in filters["test_types"]:
                return False

        if "test_types_excluded" in filters and filters["test_types_excluded"]:
            if item.get("test_type") in filters["test_types_excluded"]:
                return False

        if "remote_testing" in filters and filters["remote_testing"] is not None:
            item_remote = item.get("remote_testing")
            if item_remote is not None and item_remote != filters["remote_testing"]:
                return False

        if "adaptive" in filters and filters["adaptive"] is not None:
            item_adaptive = item.get("adaptive")
            if item_adaptive is not None and item_adaptive != filters["adaptive"]:
                return False

        if "max_duration_minutes" in filters and filters["max_duration_minutes"] is not None:
            item_duration = item.get("duration_minutes")
            if item_duration is not None and item_duration > filters["max_duration_minutes"]:
                return False

        if "languages" in filters and filters["languages"]:
            item_languages = item.get("languages", [])
            if item_languages:
                has_match = any(lang in item_languages for lang in filters["languages"])
                if not has_match:
                    return False

        return True

    def retrieve_by_names(self, names: List[str]) -> List[dict]:
        results = []
        catalog_names = [item["name"] for item in self.catalog]

        for name in names:
            match = process.extractOne(name, catalog_names, score_cutoff=50)
            if match:
                matched_name = match[0]
                for item in self.catalog:
                    if item["name"] == matched_name:
                        results.append(item)
                        logger.debug(f"Fuzzy matched '{name}' to '{matched_name}' (score: {match[1]})")
                        break

        logger.info(f"retrieve_by_names: found {len(results)} items for {len(names)} names")
        return results

    def is_valid_url(self, url: str) -> bool:
        return url in self.url_allowlist

    def find_url_by_name(self, name: str) -> Optional[str]:
        match = process.extractOne(name, [i["name"] for i in self.catalog], score_cutoff=90)
        if match:
            for item in self.catalog:
                if item["name"] == match[0]:
                    return item["url"]
        return None
