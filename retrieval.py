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
        """
        Hybrid retrieval → RRF → reranking → boilerplate filter → parents.
        debug=True — print FAISS/BM25/RRF/RERANKER top-20.
        """
        top_k = top_k or config.RERANK_TOP_N

        # --- 1. FAISS ---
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

        if debug:
            print("\nFAISS TOP-20")
            for r, (doc_id, sc) in enumerate(vector_results[:20], 1):
                ch = self.chunks[doc_id]
                print(f"{r:02d} | {sc:.4f} | {ch['doc_name']} | {ch.get('section_number','')}")

        # --- 2. BM25 ---
        tokenized_query = self._tokenize(query)

        bm25_scores = self.bm25.get_scores(tokenized_query)

        # Boost for technical tokens (fcd, vrd, fck, nrd, mrd and short codes)
        TECH_CODES = {"fcd", "fck", "fctm", "vrd", "nrd", "mrd", "fyd", "fyк", "γ", "ψ"}
        tech_boost = np.zeros_like(bm25_scores)
        for i, doc_id in enumerate(self.child_ids):
            text_lower = self.chunks[doc_id]["text"].lower()
            hits = sum(1 for code in TECH_CODES if code in text_lower and code in query.lower())
            if hits:
                tech_boost[i] = hits
        bm25_scores = bm25_scores + tech_boost * 5.0

        bm25_top_indices = np.argsort(bm25_scores)[::-1][:config.BM25_TOP_K]
        bm25_results = [
            (self.child_ids[idx], float(bm25_scores[idx]))
            for idx in bm25_top_indices
            if bm25_scores[idx] > 0
        ]

        if debug:
            print("\nBM25 TOP-20")
            for r, (doc_id, sc) in enumerate(bm25_results[:20], 1):
                ch = self.chunks[doc_id]
                print(f"{r:02d} | {sc:.4f} | {ch['doc_name']} | {ch.get('section_number','')}")



        # --- 3. RRF ---
        rrf_scores: Dict[str, float] = {}
        for rank, (doc_id, _) in enumerate(vector_results):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (config.RRF_K + rank + 1)
        for rank, (doc_id, _) in enumerate(bm25_results):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (config.RRF_K + rank + 1)

        # --- DIRECT TABLE LOOKUP (with safeguards) ---
        import re
        from collections import Counter

        table_match = re.search(
            r"(?:table|таблиц[а-я]{0,3})\s+([A-Z]?\.?\d+(?:\.\d+)*)",
            query, re.IGNORECASE,
        )
        # Standard from the query: "EN 1992" → "1992", "ACI 318" → "318"
        standard_match = re.search(
            r"\b(?:en|aci|сп|bs)\s*(\d{3,4})\b",
            query, re.IGNORECASE,
        )
        query_standard = standard_match.group(1) if standard_match else None
        query_table_upper = None

        if table_match:
            query_table_upper = table_match.group(1).upper().lstrip(".")
            print(f"\n[TABLE LOOKUP] table={query_table_upper!r}, standard={query_standard!r}")

            # Safeguard 1: count table_id frequency — if >5, it's a section number, not a table
            table_counts = Counter(
                (c.get("table_id") or "").upper().lstrip(".")
                for c in self.chunks.values()
                if not c.get("is_parent") and c.get("table_id")
            )
            freq = table_counts.get(query_table_upper, 0)

            if freq > 5:
                print(
                    f"[TABLE LOOKUP] ⚠️ '{query_table_upper}' occurs {freq} times — "
                    f"likely a section number."
                )
                # Fallback: content-based boost — look for chunks whose text
                # literally contains "Table 3.1" (or "Таблица 3.1"), and from the target standard
                if query_standard:
                    target_lit = query_table_upper.lower()
                    content_hits = []
                    for cid, ch in self.chunks.items():
                        if ch.get("is_parent"):
                            continue
                        if query_standard not in ch["doc_name"]:
                            continue
                        head = ch["text"][:800].lower()
                        if (f"table {target_lit}" in head
                                or f"таблица {target_lit}" in head
                                or f"таблице {target_lit}" in head
                                or f"табл. {target_lit}" in head):
                            content_hits.append(cid)

                    if content_hits:
                        print(
                            f"[TABLE LOOKUP] content-based: {len(content_hits)} chunks "
                            f"with 'Table {query_table_upper}' from *{query_standard}*"
                        )
                        for cid in content_hits:
                            rrf_scores[cid] = rrf_scores.get(cid, 0) + 5.0
                            print(f"  BOOST {cid} | section={self.chunks[cid].get('section_number', '')[:60]}")
                query_table_upper = None  # disable exact-match boost anyway
            else:
                # Safeguard 2: filter by the standard from the query
                matched = []
                for chunk_id, chunk in self.chunks.items():
                    if chunk.get("is_parent"):
                        continue
                    c_table = (chunk.get("table_id") or "").upper().lstrip(".")
                    if c_table != query_table_upper:
                        continue
                    if query_standard and query_standard not in chunk["doc_name"]:
                        continue
                    matched.append(chunk_id)

                if matched:
                    print(f"[TABLE LOOKUP] Found {len(matched)} chunks, boost +10.0")
                    for cid in matched:
                        rrf_scores[cid] = rrf_scores.get(cid, 0) + 10.0
                        print(f"  BOOST {cid} | section={self.chunks[cid].get('section_number', '')[:60]}")
                else:
                    print(
                        f"[TABLE LOOKUP] ⚠️ 0 chunks with table_id={query_table_upper!r}"
                        + (f" in documents *{query_standard}*" if query_standard else "")
                    )
                    if query_standard:
                        print(f"[TABLE LOOKUP] Trying without the standard filter...")
                        fallback = [
                            cid for cid, ch in self.chunks.items()
                            if not ch.get("is_parent")
                               and (ch.get("table_id") or "").upper().lstrip(".") == query_table_upper
                        ]
                        if fallback:
                            print(f"[TABLE LOOKUP] Fallback: {len(fallback)} chunks, boost +10.0")
                            for cid in fallback:
                                rrf_scores[cid] = rrf_scores.get(cid, 0) + 10.0

        fused_ids = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        if debug:
            print("\nRRF TOP-20")
            for r, (doc_id, sc) in enumerate(fused_ids[:20], 1):
                ch = self.chunks[doc_id]
                print(f"{r:02d} | {sc:.6f} | {ch['doc_name']} | {ch.get('section_number','')}")

        # --- 4. Reranking ---
        if not fused_ids:
            return []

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

        if debug:
            print("\nRERANKER TOP-20 (BEFORE filter)")
            for r, (doc_id, sc) in enumerate(reranked[:20], 1):
                ch = self.chunks[doc_id]
                print(f"{r:02d} | {sc:.4f} | {ch['doc_name']} | {ch.get('section_number','')}")

        # --- 5. Boilerplate filter ---
        SKIP_MARKERS = (
            "строчные буквы греческого",
            "greek lower case letters",
            "edict of government",
            "in order to promote public education",
            "обозначения символов",
            "symbols and abbreviations",
            # NEW: preambles and irrelevant sections
            "статус и область применения",
            "расчетные сроки службы",
            "использование результатов испытаний",
            "дополнительные сведения о en",
            "область применения еврокодов",
            "национальные стандарты, реализующие",
        )
        reranked_filtered = [
            (doc_id, score) for doc_id, score in reranked
            if not any(
                marker in self.chunks[doc_id].get("section_number", "").lower()
                or marker in self.chunks[doc_id]["text"][:300].lower()
                for marker in SKIP_MARKERS
            )
        ]

        # If the filter removed too many — return some of the filtered ones
        if len(reranked_filtered) < top_k:
            reranked_filtered = reranked  # fallback: no filter

        if debug:
            print(f"\nAfter filter: {len(reranked_filtered)} of {len(reranked)}")

        # --- 6. Final assembly: child for tables, parent for everything else ---
        final_chunks = []
        seen_ids = set()

        for doc_id, score in reranked_filtered:
            if len(final_chunks) >= top_k:
                break

            child_chunk = self.chunks[doc_id]
            c_table = (child_chunk.get("table_id") or "").upper().lstrip(".")

            # Case 1: table query + matching child → return the child directly
            if query_table_upper and c_table == query_table_upper:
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
                continue

            # Case 2: normal query → parent for context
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
                # No parent → child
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