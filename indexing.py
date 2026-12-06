"""
Indexing module: PDF parsing, hierarchical chunking, index creation.
"""
import env_setup  # noqa: F401  ← FIRST, before everything else
import os
os.environ["PYTHONIOENCODING"] = "utf-8"
import torch
import shutil   # NEW

import json
import pickle
import sqlite3
from pathlib import Path
from typing import List, Dict, Any

import numpy as np

from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from transformers import AutoTokenizer
from sentence_transformers import SentenceTransformer
import faiss
from rank_bm25 import BM25Okapi

import config
import re
import time


class Indexer:
    """Class for building all indices from PDF documents."""

    def __init__(self):
        # 1. Initialize Docling parser
        pipeline_options = PdfPipelineOptions()
        # keep tables
        pipeline_options.do_table_structure = True

        # disable OCR entirely
        pipeline_options.do_ocr = False

        pipeline_options.accelerator_options.device = config.indexing_device

        self.converter = DocumentConverter(
            format_options={"pdf": PdfFormatOption(pipeline_options=pipeline_options)}
        )
        print(f"[INFO] Docling: device={pipeline_options.accelerator_options.device}")
        # 2. Initialize chunker (using the tokenizer from the embedding model)
        tokenizer = HuggingFaceTokenizer(
            tokenizer=AutoTokenizer.from_pretrained(config.EMBEDDING_MODEL_NAME),
            max_tokens=config.EMBEDDING_MODEL_MAX_TOKENS,
        )
        self.child_chunker = HybridChunker(
            tokenizer=tokenizer,
            max_tokens=config.CHILD_CHUNK_MAX_TOKENS,
        )
        # 3. Embedding model (on GPU if available)
        self.embedder = SentenceTransformer(
            config.EMBEDDING_MODEL_NAME,
            device=config.indexing_device,
            model_kwargs=config.torch_dtype,
        )
        if config.indexing_device == "cuda":
            self.embedder.half()
        self.embedder.max_seq_length = config.EMBEDDING_MAX_SEQ_LENGTH
        print(
            f"[INFO] Embedder: {self.embedder.device}, "
            f"max_seq_length={self.embedder.max_seq_length}"
        )
        # 4. Storage for metadata
        self.conn = sqlite3.connect(config.DB_PATH)
        self._create_tables()

    def _create_tables(self):
        """Creates tables for chunk metadata."""

        self.conn.execute("""
                      CREATE TABLE IF NOT EXISTS chunks
                      (
                          id              TEXT PRIMARY KEY,
                          doc_name        TEXT,
                          doc_version     TEXT,
                          language        TEXT,
                          domain          TEXT,
                          chapter         TEXT,
                          subchapter      TEXT,
                          table_id        TEXT,
                          formula_id      TEXT,
                          section_number  TEXT,
                          parent_id       TEXT,
                          text            TEXT,
                          is_parent       INTEGER
                      )
        """)
        self.conn.commit()

    def parse_pdf(self, pdf_path: Path) -> Any:
        """Parses a PDF into a structured Docling document."""
        print(f"  Parsing: {pdf_path.name}...")
        try:
            result = self.converter.convert(str(pdf_path))
            return result.document

        except Exception as e:
            print(f"[ERROR] Failed to process {pdf_path.name}: {e}")
            return None

    def chunk_document(
            self,
            doc,
            doc_name: str,
            doc_version: str = "unknown",
            language: str = "ru",
            domain: str = "construction",
    ) -> List[Dict]:

        child_chunks = list(self.child_chunker.chunk(doc))
        result = []
        valid_children = []

        for idx, chunk in enumerate(child_chunks):

            text = (chunk.text or "").strip()

            # -------------------------
            # 1. Discard empty
            # -------------------------
            if not text:
                continue

            # -------------------------
            # 2. Remove EU boilerplate
            # -------------------------
            if (
                    "EDICT OF GOVERNMENT" in text
                    or "In order to promote public education and public safety" in text[:300]
            ):
                continue

            # -------------------------
            # 3. Split huge chunks
            # -------------------------

            if len(text) > config.MAX_CHILD_CHARS:

                split_parts = []

                for start in range(
                        0,
                        len(text),
                        config.MAX_CHILD_CHARS
                ):
                    split_parts.append(
                        text[
                            start:start + config.MAX_CHILD_CHARS
                        ]
                    )

            else:

                split_parts = [text]

            # -------------------------
            # 4. Create child for each piece
            # -------------------------
            for part_idx, part_text in enumerate(split_parts):

                # -------------------------
                # 5. Remove too short ones
                # -------------------------

                word_count = len(part_text.split())

                if word_count < 12:
                    continue

                # -------------------------
                # 6. OCR garbage detector
                # -------------------------

                words = part_text.split()

                real_words = 0

                for w in words:

                    cleaned = "".join(
                        ch
                        for ch in w
                        if ch.isalpha()
                    )

                    if len(cleaned) >= 3:
                        real_words += 1

                quality_ratio = real_words / max(len(words), 1)

                if quality_ratio < 0.35:
                    continue

                section = self._extract_section_number(chunk)

                m = re.search(
                    r"\n(\d+(?:\.\d+)+[^\n]{0,120})",
                    part_text[:1000]
                )

                if m:
                    section = m.group(1).strip()

                child_record = {
                    "id": f"{doc_name}_child_{idx}_{part_idx}",
                    "doc_name": doc_name,
                    "doc_version": doc_version,
                    "language": language,
                    "domain": domain,
                    "chapter": self._extract_chapter(chunk),
                    "subchapter": self._extract_subchapter(chunk),
                    "table_id": self._extract_table_id(part_text),
                    "formula_id": self._extract_formula_id(part_text),
                    "section_number": section,
                    "parent_id": None,
                    "text": part_text,
                    "is_parent": False,
                }

                valid_children.append(child_record)

        print(
            f"[INFO] Valid child chunks: {len(valid_children)}"
        )

        large_chunks = [
            c
            for c in valid_children
            if len(c["text"]) > config.MAX_CHILD_CHARS
        ]

        print(
            f"[INFO] Large chunks after cleanup: {len(large_chunks)}"
        )

        parent_token_limit = config.PARENT_CHUNK_MAX_TOKENS
        parent_buffer = []
        estimated_tokens = 0
        parent_idx = 0

        # helper flush function
        def flush(children, idx):
            pid = f"{doc_name}_parent_{idx}"
            parent_text = "\n\n".join(x["text"] for x in children)
            parent_record = {
                "id": pid,
                "doc_name": doc_name,
                "doc_version": doc_version,
                "language": language,
                "domain": domain,
                "chapter": children[0].get("chapter"),
                "subchapter": children[0].get("subchapter"),
                "table_id": None,
                "formula_id": None,
                "section_number": children[0].get("section_number", ""),
                "parent_id": None,
                "text": parent_text,
                "is_parent": True,
            }
            result.append(parent_record)
            for ch in children:
                if ch["parent_id"] is None:  # first-parent wins
                    ch["parent_id"] = pid
                result.append(ch)

        for child in valid_children:
            child_tokens = max(1, int(len(child["text"].split()) * 1.3))
            if estimated_tokens + child_tokens > parent_token_limit and parent_buffer:
                flush(parent_buffer, parent_idx)
                parent_idx += 1
                overlap = parent_buffer[-3:] if len(parent_buffer) >= 3 else parent_buffer[:]
                parent_buffer = list(overlap)
                estimated_tokens = sum(int(len(x["text"].split()) * 1.3) for x in parent_buffer)
            parent_buffer.append(child)
            estimated_tokens += child_tokens

        if parent_buffer:
            flush(parent_buffer, parent_idx)

        # --- DEDUPLICATION: always, at the very end ---
        seen = set()
        deduped = []
        for c in result:
            if c["id"] in seen:
                continue
            seen.add(c["id"])
            deduped.append(c)
        return deduped

    @staticmethod
    def _extract_section_number(chunk) -> str:
        """Tries to extract the section number from the chunk metadata."""
        try:
            # Docling may store headings in meta.headings
            headings = getattr(chunk.meta, "headings", [])
            if headings:
                return str(headings[-1])
        except Exception:
            pass
        return ""

    @staticmethod
    def _extract_chapter(chunk):

        try:
            headings = getattr(chunk.meta, "headings", [])

            if not headings:
                return None

            m = re.match(
                r"^(\d+)",
                str(headings[0]),
            )
            return m.group(1) if m else None

        except Exception:
            return None

    @staticmethod
    def _extract_subchapter(chunk):

        try:
            headings = getattr(chunk.meta, "headings", [])

            if not headings:
                return None

            m = re.match(
                r"^(\d+(?:\.\d+)*)",
                str(headings[-1])
            )

            return m.group(1) if m else None

        except Exception:
            return None

    @staticmethod
    def _extract_table_id(text: str):

        search_area = text[:5000]

        matches = re.finditer(
            r"(?:table|tab\.?|таблица|табл\.?)\s+([A-Z]?\.\d+[A-Z]?|\d+(?:\.\d+)*[A-Z]?)",
            search_area,
            re.IGNORECASE,
        )

        for match in matches:
            table_id = match.group(1).upper()

            return table_id

        return None



    @staticmethod
    def _extract_formula_id(text: str):
        # X.Y or X.Y.Z, with optional letter suffix
        for m in re.finditer(r"\((\d+\.\d+(?:\.\d+)*[a-z]?)\)", text):
            return m.group(1)
        return None

    @staticmethod
    def extract_version(stem: str) -> str:
        for part in reversed(stem.split("_")):
            if re.fullmatch(r"\d{4}", part):
                return part
            if re.fullmatch(r"\d+(\.\d+)+", part):
                return part
            if re.fullmatch(r"\d{2,4}-\d{2}", part):
                return part

        # NEW: fallback — search for a year anywhere
        m = re.search(r"\b(19\d{2}|20\d{2})\b", stem)
        if m:
            return m.group(1)

        # NEW: fallback — standard number (EN 1992 / 318.25)
        m = re.search(r"\d{1,5}(?:\.\d+){1,3}", stem)
        return m.group(0) if m else "unknown"

    KNOWN_DOMAINS = {"construction", "dev"}

    @classmethod
    def infer_domain(cls, pdf_path: Path) -> str:
        """Determines the domain from the first subfolder relative to DATA_DIR or DATA_INDEXED_DIR."""
        try:
            if pdf_path.is_relative_to(config.DATA_INDEXED_DIR):
                rel = pdf_path.relative_to(config.DATA_INDEXED_DIR)
            else:
                rel = pdf_path.relative_to(config.DATA_DIR)
        except ValueError:
            return "construction"
        if len(rel.parts) >= 2 and rel.parts[0].lower() in cls.KNOWN_DOMAINS:
            return rel.parts[0].lower()
        return "construction"

    def build_indexes(self):
        """Incremental indexing: only new PDFs, append to indices."""
        new_pdfs, new_doc_names = self._discover_new_pdfs()

        if not new_pdfs:
            print("[INFO] No new PDFs to index. Indices unchanged.")
            return

        print(f"[INFO] New PDFs: {len(new_pdfs)}")
        for p in new_pdfs:
            rel = p.relative_to(
                config.DATA_INDEXED_DIR if p.is_relative_to(config.DATA_INDEXED_DIR) else config.DATA_DIR)
            print(f"   + {rel}")

        # --- Load existing state ---
        is_first_run = (
            config.REBUILD_FROM_SCRATCH
            or not config.FAISS_INDEX_PATH.exists()
            or not config.EMBEDDINGS_PATH.exists()
            or not config.CHUNKS_PATH.exists()
        )

        if is_first_run:
            print("[INFO] Building from scratch (no indices or REBUILD=True)")
            old_chunks = []
            old_child_ids = []
            old_embeddings = None
        else:
            print("[INFO] Incremental build")
            old_chunks = self._load_existing_chunks()
            old_child_ids = self._load_existing_child_ids()
            old_embeddings = self._load_existing_embeddings()
            if old_embeddings is None or len(old_child_ids) != old_embeddings.shape[0]:
                print("[WARN] embeddings.npy missing or incompatible — rebuilding from scratch")
                is_first_run = True
                old_chunks, old_child_ids, old_embeddings = [], [], None

        # --- Parse new PDFs ---
        new_chunks = []
        for pdf_path in new_pdfs:
            doc_name = self._doc_name_from_path(pdf_path)
            doc_version = self.extract_version(pdf_path.stem)
            domain = self.infer_domain(pdf_path)
            language = self._detect_language(pdf_path.stem)

            print(f"[INFO] Domain={domain}, Version={doc_version}, Lang={language}")
            doc = self.parse_pdf(pdf_path)
            if doc is None:
                continue
            chunks = self.chunk_document(doc, doc_name, doc_version, language, domain)
            new_chunks.extend(chunks)
            print(f"[OK] {len(chunks)} chunks (incl. parents)")

        if not new_chunks:
            print("[ERROR] No PDF could be processed")
            return

        # NEW: check for degenerate case
        new_children_check = [c for c in new_chunks if not c["is_parent"] and c["text"].strip()]

        if not new_children_check and is_first_run:
            print("[ERROR] New PDFs produced no children, embeddings not created")
            return

        # --- Merge chunks (dedupe by ID, replace old chunks from re-processed docs) ---
        if is_first_run:
            all_chunks = new_chunks
        else:
            # Remove old chunks for the same doc_name (in case of reprocessing)
            merged = [c for c in old_chunks if c["doc_name"] not in new_doc_names]
            chunks_by_id = {c["id"]: c for c in merged}
            for c in new_chunks:
                chunks_by_id[c["id"]] = c
            all_chunks = list(chunks_by_id.values())

        # --- Save chunks.jsonl ---
        with open(config.CHUNKS_PATH, "w", encoding="utf-8") as f:
            for chunk in all_chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        print(f"[OK] Saved {len(all_chunks)} chunks")

        # --- SQLite (INSERT OR REPLACE — idempotent) ---
        rows = [
            (c["id"], c["doc_name"], c["doc_version"], c["language"],
             c.get("domain", "construction"), c.get("chapter"), c.get("subchapter"),
             c.get("table_id"), c.get("formula_id"), c["section_number"],
             c["parent_id"], c["text"], int(c["is_parent"]))
            for c in all_chunks
        ]
        self.conn.executemany(
            """INSERT OR REPLACE INTO chunks
               (id, doc_name, doc_version, language, domain, chapter, subchapter,
                table_id, formula_id, section_number, parent_id, text, is_parent)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            rows,
        )
        self.conn.commit()
        print("[OK] SQLite updated")

        # --- Children ---
        all_children = [c for c in all_chunks if not c["is_parent"] and c["text"].strip()]
        new_children = [c for c in new_chunks if not c["is_parent"] and c["text"].strip()]

        print(f"[INFO] Total children: {len(all_children)}, of which new: {len(new_children)}")

        # --- Embeddings only for NEW children ---
        if new_children:
            print(f"[INFO] Generating embeddings for {len(new_children)} new children...")
            new_emb = self.embedder.encode(
                [c["text"] for c in new_children],
                batch_size=config.EMBED_BATCH_SIZE,
                show_progress_bar=True,
                normalize_embeddings=True,
            )
            new_emb = np.array(new_emb).astype("float32")
        else:
            new_emb = np.empty((0, old_embeddings.shape[1] if old_embeddings is not None else 1024), dtype="float32")

        # --- Assemble the final embedding array in the order of all_children ---
        if is_first_run:
            final_emb = new_emb
        else:
            old_id_to_idx = {cid: i for i, cid in enumerate(old_child_ids)}
            new_id_to_idx = {c["id"]: i for i, c in enumerate(new_children)}
            rows_emb = []
            for c in all_children:
                cid = c["id"]
                if cid in new_id_to_idx:            # new (or reprocessed) — takes priority
                    rows_emb.append(new_emb[new_id_to_idx[cid]])
                elif cid in old_id_to_idx:
                    rows_emb.append(old_embeddings[old_id_to_idx[cid]])
                else:
                    raise RuntimeError(f"Child {cid} not found in old/new embeddings")
            final_emb = np.array(rows_emb, dtype="float32")

        # --- Save embeddings.npy (for the next increment) ---
        np.save(config.EMBEDDINGS_PATH, final_emb)
        print(f"[OK] embeddings.npy: {final_emb.shape}")

        # --- Rebuild FAISS ---
        faiss_index = faiss.IndexFlatIP(final_emb.shape[1])
        faiss_index.add(final_emb)
        faiss.write_index(faiss_index, str(config.FAISS_INDEX_PATH))
        print(f"[OK] FAISS: {faiss_index.ntotal} vectors")

        # --- Rebuild BM25 (fast, ~1-2 sec for 20k docs) ---
        tokenized_corpus = [self._tokenize(c["text"]) for c in all_children]
        bm25 = BM25Okapi(tokenized_corpus)
        with open(config.BM25_INDEX_PATH, "wb") as f:
            pickle.dump(bm25, f)
        print(f"[OK] BM25: {len(tokenized_corpus)} docs")

        # --- child_ids.json ---
        with open(config.INDEX_DIR / "child_ids.json", "w", encoding="utf-8") as f:
            json.dump([c["id"] for c in all_children], f, ensure_ascii=False)
        print("[OK] child_ids.json saved")

        # --- Move PDFs to data_indexed/ ---
        for pdf_path in new_pdfs:
            if not pdf_path.is_relative_to(config.DATA_DIR):
                continue  # in REBUILD mode the PDF may already be in data_indexed
            rel_path = pdf_path.relative_to(config.DATA_DIR)
            target = config.DATA_INDEXED_DIR / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(pdf_path), str(target))
            print(f"[MOVE] {pdf_path.name} → data_indexed/")

        print("=" * 60)
        print("[DONE] Indexing complete")
        print("=" * 60)

    # ---------- Helpers ----------

    def _discover_new_pdfs(self):
        """Returns (new_pdfs, new_doc_names): PDFs to parse and their doc_name."""
        all_pdfs = list(config.DATA_DIR.rglob("*.pdf"))
        new_pdfs, new_doc_names = [], []

        for p in all_pdfs:
            rel = p.relative_to(config.DATA_DIR)
            indexed = config.DATA_INDEXED_DIR / rel
            if not config.REBUILD_FROM_SCRATCH and indexed.exists():
                # If the file in data/ is newer than in data_indexed/ — reindex
                if indexed.stat().st_mtime >= p.stat().st_mtime:
                    continue
                print(f"[REINDEX] {p.name} updated (mtime newer)")
            new_pdfs.append(p)
            new_doc_names.append(str(rel.with_suffix("")).replace("\\", "/"))

        if config.REBUILD_FROM_SCRATCH:
            # In rebuild also add PDFs from data_indexed/
            for p in config.DATA_INDEXED_DIR.rglob("*.pdf"):
                new_pdfs.append(p)
                rel = p.relative_to(config.DATA_INDEXED_DIR)
                new_doc_names.append(str(rel.with_suffix("")).replace("\\", "/"))

        return new_pdfs, set(new_doc_names)

    def _doc_name_from_path(self, pdf_path: Path) -> str:
        """doc_name = relative path from DATA_DIR or DATA_INDEXED_DIR."""
        if pdf_path.is_relative_to(config.DATA_INDEXED_DIR):
            rel = pdf_path.relative_to(config.DATA_INDEXED_DIR)
        else:
            rel = pdf_path.relative_to(config.DATA_DIR)
        return str(rel.with_suffix("")).replace("\\", "/")

    @staticmethod
    def _detect_language(stem: str) -> str:
        s = stem.lower()
        if any(t in s for t in ("_ru", "ru_", "russian", "_rus", "rus_", "(rus)", "(ru)")):
            return "ru"
        if any(t in s for t in ("_en", "en_", "english", "_eng", "eng_")):
            return "en"
        return "ru" if any("а" <= c <= "я" or c == "ё" for c in s) else "en"

    def _load_existing_chunks(self):
        chunks = []
        with open(config.CHUNKS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                chunks.append(json.loads(line))
        return chunks

    def _load_existing_child_ids(self):
        with open(config.INDEX_DIR / "child_ids.json", "r", encoding="utf-8") as f:
            return json.load(f)

    def _load_existing_embeddings(self):
        if not config.EMBEDDINGS_PATH.exists():
            return None
        return np.load(config.EMBEDDINGS_PATH)

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Simple tokenization for BM25 (can be improved for Russian/English)."""
        text = text.lower()
        # Extract words and numbers
        tokens = re.findall(
            r"[\wø∅γφλμ]+(?:[./_\-][\wø∅γφλμ]+)*",
            text,
        )
        return tokens

    def close(self):
        self.conn.close()


if __name__ == "__main__":
    indexer = Indexer()
    try:
        indexer.build_indexes()
    finally:
        indexer.close()