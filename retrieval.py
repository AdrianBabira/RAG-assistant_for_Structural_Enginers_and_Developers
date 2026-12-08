"""
Hybrid retrieval and reranking module.
"""
import env_setup  # noqa: F401  ← FIRST, before everything else

import torch

import json
import pickle
from typing import List, Dict, Tuple

import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from gguf_embedding import GGUFEmbeddingModel

import config


class HybridRetriever:
    """Hybrid retrieval (FAISS + BM25) with RRF and reranking."""

    def __init__(self):
        # 1. Load the FAISS index
        self.faiss_index = faiss.read_index(str(config.FAISS_INDEX_PATH))
        # 2. Load the BM25 index
        with open(config.BM25_INDEX_PATH, "rb") as f:
            self.bm25: BM25Okapi = pickle.load(f)
        # 3. Load the child chunk ID order
        with open(config.INDEX_DIR / "child_ids.json", "r", encoding="utf-8") as f:
            self.child_ids: List[str] = json.load(f)
        # 4. Load all chunks (for fast lookup by ID)
        self.chunks: Dict[str, Dict] = {}
        with open(config.CHUNKS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                chunk = json.loads(line)
                self.chunks[chunk["id"]] = chunk
        # 5. Embedding model for queries
        self.embedder = GGUFEmbeddingModel(
            config.QUERY_EMBEDDING_MODEL
        )
        # 6. Reranker
        self.reranker = CrossEncoder(
            config.RERANKER_MODEL_NAME,
            device="cpu",
        )


    def search(self, query: str, top_k: int = None, debug: bool = False) -> List[Dict]:
        """Простой retrieval: FAISS + BM25 → RRF → reranker → parents."""
        top_k = top_k or config.RERANK_TOP_N

        # 1. FAISS
        query_embedding = self.embedder.encode(
            [query], normalize_embeddings=True, is_query=True,
        )
        query_embedding = np.array(query_embedding).astype("float32")
        distances, indices = self.faiss_index.search(query_embedding, config.VECTOR_TOP_K)
        vector_results = [
            (self.child_ids[idx], float(dist))
            for idx, dist in zip(indices[0], distances[0])
            if idx != -1
        ]

        # 2. BM25
        tokenized_query = self._tokenize(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)
        bm25_top_indices = np.argsort(bm25_scores)[::-1][:config.BM25_TOP_K]
        bm25_results = [
            (self.child_ids[idx], float(bm25_scores[idx]))
            for idx in bm25_top_indices
            if bm25_scores[idx] > 0
        ]

        # 3. RRF
        rrf_scores: Dict[str, float] = {}
        for rank, (doc_id, _) in enumerate(vector_results):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (config.RRF_K + rank + 1)
        for rank, (doc_id, _) in enumerate(bm25_results):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (config.RRF_K + rank + 1)

        fused_ids = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        if not fused_ids:
            return []

        # 4. Реранкинг
        candidate_ids = [doc_id for doc_id, _ in fused_ids[:config.RERANK_CANDIDATES]]
        if not candidate_ids:
            return []
        candidate_texts = [self.chunks[doc_id]["text"] for doc_id in candidate_ids]
        rerank_scores = self.reranker.predict(
            [(query, text) for text in candidate_texts],
            batch_size=config.RERANK_BATCH_SIZE,
            show_progress_bar=False,
        )
        reranked = sorted(
            zip(candidate_ids, rerank_scores),
            key=lambda x: x[1],
            reverse=True,
        )

        # 5. SKIP_MARKERS — только boilerplate (без adaptive)
        # В LLM-first режиме фильтруем ТОЛЬКО чистый boilerplate.
        # Преамбулы, assumptions, scope — оставляем: LLM сама разберётся.
        SKIP_MARKERS = (
            "edict of government",
            "in order to promote public education",
        )
        reranked_filtered = [
            (doc_id, score) for doc_id, score in reranked
            if not any(
                marker in self.chunks[doc_id].get("section_number", "").lower()
                or marker in self.chunks[doc_id]["text"][:300].lower()
                for marker in SKIP_MARKERS
            )
        ]

        # 6. Parents
        final_chunks = []
        seen_ids = set()
        for doc_id, score in reranked_filtered:
            if len(final_chunks) >= top_k:
                break
            child_chunk = self.chunks[doc_id]
            parent_id = child_chunk.get("parent_id")

            if parent_id and parent_id in self.chunks:
                parent_chunk = self.chunks[parent_id]
                if parent_chunk["id"] in seen_ids:
                    continue
                seen_ids.add(parent_chunk["id"])
                final_chunks.append({
                    "id": parent_chunk["id"],
                    "text": parent_chunk["text"],
                    "doc_name": parent_chunk["doc_name"],
                    "doc_version": parent_chunk["doc_version"],
                    "domain": parent_chunk.get("domain", "construction"),
                    "section_number": parent_chunk["section_number"],
                    "language": parent_chunk["language"],
                    "chapter": parent_chunk.get("chapter"),
                    "subchapter": parent_chunk.get("subchapter"),
                    "table_id": parent_chunk.get("table_id"),
                    "formula_id": parent_chunk.get("formula_id"),
                    "rerank_score": float(score),
                    "source_child_id": doc_id,
                })
            else:
                if child_chunk["id"] in seen_ids:
                    continue
                seen_ids.add(child_chunk["id"])
                final_chunks.append({
                    "id": child_chunk["id"],
                    "text": child_chunk["text"],
                    "doc_name": child_chunk["doc_name"],
                    "doc_version": child_chunk["doc_version"],
                    "domain": child_chunk.get("domain", "construction"),
                    "section_number": child_chunk["section_number"],
                    "language": child_chunk["language"],
                    "chapter": child_chunk.get("chapter"),
                    "subchapter": child_chunk.get("subchapter"),
                    "table_id": child_chunk.get("table_id"),
                    "formula_id": child_chunk.get("formula_id"),
                    "rerank_score": float(score),
                    "source_child_id": doc_id,
                })

        return final_chunks

    @staticmethod
    def _tokenize(text: str) -> List[str]:

        import re

        text = text.lower()

        tokens = re.findall(
            r"[\wø∅γφλμ]+(?:[./_\-][\wø∅γφλμ]+)*",
            text,
        )

        stop_words = {
            "что",
            "такое",
            "какой",
            "какая",
            "какие",
            "как",
            "где",
            "когда",
            "согласно",
            "для",
            "при",
            "по",
            "в",
            "на",
            "и",
            "или",
            "the",
            "what",
            "is",
            "are",
            "of",
            "according",
            "to",
        }

        return [
            token
            for token in tokens
            if token not in stop_words
        ]