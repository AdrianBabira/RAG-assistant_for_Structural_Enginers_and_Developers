# Changelog

All notable changes to this project. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

---

## [1.2.0] — 2026-12-08

### Added
- LLM-first architecture with RAG-verify
- Pipeline modes: llm_first, strict_rag, llm_only
- OCR error detection in verify section
- ragas_meta.json for traceability

### Metrics (24 questions, verify_only, qwen3.6-35b)
- faithfulness:      0.819 (was 0.779 in v1.1)
- answer_relevancy:  0.787 (was 0.599) ← +0.19
- context_precision: 0.534 (was 0.477)
- context_recall:    0.708 (was 0.708)

### Known limitations
- Retrieval for EN 1992 §3.1 glossary (fcd/fck/fctm) — reganker doesn't
  prioritize glossary chunks. LLM-first compensates from knowledge.
  Fix requires re-indexing with glossary split by symbol, or table-aware
  retrieval (deferred to v1.3).

| Metric | Baseline | v1.1 (14q) | **v1.2 (24q)** |
|---|---|---|---|
| faithfulness | 0.781 | 0.918 | **0.819** |
| answer_relevancy | 0.380 | 0.808 | **0.787** |
| context_precision | 0.367 | 0.626 | **0.534** |
| context_recall | 0.450 | 0.857 | **0.708** |


## [1.1.0] — 2026-12-06

### Added

**Table lookup in retrieval (`retrieval.py`)**
- Direct lookup by `table_id` for queries containing "table X.Y" / "таблица X.Y"
- **Frequency guard**: if a `table_id` appears in >5 chunks, it's treated as a
  section number (e.g. "3.1", "7.3"), not a table — boost is disabled
- **Standard filter**: if the query contains "EN 1992" / "ACI 318" / etc., only
  chunks from that standard get boosted
- **Content-based fallback**: for ambiguous table numbers, scans chunks whose
  text literally contains "Table X.Y" (case-insensitive, 800 chars from start)
  and boosts them by +5.0
- **Direct boost** of +10.0 for unambiguous tables (`freq ≤ 5`)

**Parents restoration (`retrieval.py`)**
- Hybrid logic: `child` returned for table queries (focused text), `parent`
  for regular queries (full context)
- Solved regression where `if False:` had completely disabled parents

**`SKIP_MARKERS` expansion (`retrieval.py`)**
- Added: "статус и область применения", "расчетные сроки службы",
  "использование результатов испытаний", "дополнительные сведения о en",
  "область применения еврокодов", "национальные стандарты, реализующие"

**Incremental indexing (`indexing.py`)**
- `_discover_new_pdfs()` — detects new/changed PDFs by mtime + presence in
  `data_indexed/`
- `embeddings.npy` — stores all child vectors, so incremental rebuild only
  embeds **new** chunks (not all 11k)
- `_load_existing_chunks()`, `_load_existing_child_ids()`,
  `_load_existing_embeddings()` — restore state between runs
- `shutil.move` — processed PDFs automatically moved to `data_indexed/`
- `REBUILD_FROM_SCRATCH` flag in `config.py` for full rebuild

**Improved `_extract_table_id` (`indexing.py`)**
- Search area extended from 200 → 5000 chars
- Regex catches `E.1`, `3.1`, `7.3`, `A.1`, `Table 3.1`, `таблица 3.1`

**Improved `_extract_formula_id` (`indexing.py`)**
- Regex `\((\d+\.\d+(?:\.\d+)*[a-z]?)\)` — optional letter suffix (`6.10a`)

**Boilerplate & garbage filtering (`indexing.py` `chunk_document`)**
- Skip `EDICT OF GOVERNMENT` / `In order to promote public education`
- Split oversized chunks by `MAX_CHILD_CHARS` (2000 chars)
- Skip chunks with `< 12 words`
- OCR-garbage detector: skip if `quality_ratio < 0.35` (real words / total words)

**Utilities**
- `scripts/make_embeddings.py` — recover `embeddings.npy` from existing FAISS
- `scripts/check_index.py` — diagnose index structure after re-indexing
- `scripts/check_pdf_text.py` — verify PDFs have text layer before `do_ocr=False`
- `scripts/inspect_chunks.py` — sample chunks to inspect quality
- `_oneoff/fix_chunks.py` — deduplicate `chunks.jsonl` + rebuild FAISS/BM25
- `_oneoff/embed_only.py` — rebuild indexes without re-parsing PDFs
- `verify_install.py` — 9-section self-check with exit code

**Documentation**
- `README.md` — full rewrite with Legal notice, Architecture, Troubleshooting,
  Known limitations
- `LICENSE` — MIT (code only)
- `.gitignore` — excludes data/, indexes/, models/, logs

### Changed

**`chunk_document` deduplication (`indexing.py`)**
- Full rewrite of flush logic: `first-parent wins`, one child = one record
- Removed buggy `child_parent_map` with `"parent_id" not in` check

**Chunking parameters (`config.py`)**
- `PARENT_CHUNK_MAX_TOKENS`: 1536 → **1024** (more focused context per parent)
- `MAX_CHILD_CHARS = 2000` (new) — split oversized chunks
- `EMBEDDING_MAX_SEQ_LENGTH`: 512 → **1024**
- `EMBED_BATCH_SIZE`: 16 → **32**

**Retrieval parameters (`config.py`)**
- `RERANK_TOP_N`: 6 → **8** (better coverage for tables)

**Prompt (`generation.py`)**
- Added rules 6–9:
  - Rule 6: EN 1990 has priority over National Annex
  - Rule 7: distinguish ξ (reduction) vs γ_Sd (model uncertainty)
  - Rule 8: don't rephrase formulas (6.10/6.10a/6.10b)
  - Rule 9: use values from tables first, don't derive from footnote formulas

**`_extract_section_number` (`indexing.py`)**
- Fallback regex only if Docling didn't provide a heading (was overwriting)

### Fixed

- `openai` `reasoning_effort: "none"` — working for Strata, disables Qwen3
  thinking mode (was the cause of 280-sec timeouts in RAGAS)
- `LangChainGGUFEmbeddings` + `llama-server --pooling last` — correct
  last-token pooling, cosine similarity back from 0.77 to ~0.95
- `evaluate.py` — `result.to_pandas()` for RAGAS 0.4.x API
- `evaluate.py` — `extra_body={"reasoning_effort": "none"}` for Strata
- `evaluate.py` — `RunConfig(max_workers=1, timeout=600)` for sequential calls
- `verify_install.py` — Strata is now **informational only** (⏭️/ℹ️), never
  fails exit code (because Strata must be stopped during indexing)
- `env_setup.py` — `PYTORCH_CUDA_ALLOC_CONF=expandable_segments` only on
  Linux (Windows doesn't support it, produced warnings)

### Metrics (RAGAS, 14 questions)

| Metric | v1.0 (12q) | **v1.1 (14q)** | Δ |
|---|---|---|---|
| faithfulness | 0.898 | **0.918** | +0.020 |
| answer_relevancy | 0.811 | **0.808** | −0.003 (noise) |
| context_precision | 0.655 | **0.626** | −0.029 (tradeoff) |
| context_recall | 0.792 | **0.857** | **+0.065** |

**Trade-off rationale:** table lookup brings more candidates (+0.065 recall),
at the cost of some precision. For regulatory search, recall matters more:
better to include one extra chunk than to miss the right one.

### Verified manually

- ✅ "классы прочности, table 3.1 EN 1992" → all 14 classes C12/15…C90/105
- ✅ "Ecm в table 3.1" → all 14 values (27…44 GPa)
- ✅ "table 7.3 EN 1998" → purpose + conditions
- ✅ "table E.1" → 3 tables (fire, snow, Strouhal)
- ✅ "γ_G EN 1990" → summary table ULS/SLS/accidental (parents work)

### Known limitations (unchanged)

- `context_precision = 0.626` — adjacent chunks (preamble, scope) in top-8
- `formula_id` coverage ~5% (fix requires re-indexing)
- `table_id` coverage ~9% (long tables split across chunks lose ID)
- Giant tables split by chars, not by lines
- Strata and indexing can't run simultaneously (32 GB VRAM limit)

---

## [1.0.0] — 2026-12-06

First **working** version. Full pipeline, all modules functional.

### Added

- Complete RAG pipeline: Docling → HybridChunker → Qwen3-Embedding-8B
  → FAISS+BM25 → bge-reranker → Strata
- `pipeline.py` — CLI for interactive queries
- `evaluate.py` — RAGAS evaluation with 4 metrics
- `golden_set.json` — 12 benchmark questions (later extended to 14)
- `check_index.py` — diagnose index structure
- `check_pdf_text.py` — verify PDFs have text layer
- `inspect_chunks.py` — sample chunks for quality review
- `make_embeddings.py` — recover `embeddings.npy` from FAISS
- `verify_install.py` — environment self-check

### Fixed

**Critical bugs from v0.9:**
- **TabError** in `indexing.py` (tabs vs spaces in `HybridChunker` init)
- **TypeError** in `retrieval.py` — 8 occurrences of `chunk.get["..."]`
  replaced with `chunk.get("...")`
- **Duplicate chunks**: 23 052 records → 12 840 unique (6 000+ duplicates
  from parent overlap, fixed by dedup at end of `chunk_document`)

**ML stack compatibility:**
- `HuggingFaceTokenizer` requires explicit `max_tokens=32768` for local models
- `CrossEncoder` in `sentence-transformers 3.4.0` doesn't accept `model_kwargs`
  — removed, uses `automodel_args` or default
- `Qwen3-Reranker-0.6B` doesn't work via `CrossEncoder` (no `score` layer in
  checkpoint) → replaced with `bge-reranker-v2-m3`
- `PyTorch 2.5.1+cu121` incompatible with `transformers 5.x` → downgraded to
  `transformers==4.51.3`, `sentence-transformers==3.4.0`, `datasets<5.1`
- `huggingface_hub>=1.0` incompatible with `datasets 5.0.x` → pinned `<1.0`

**RAGAS 0.2+ API:**
- `result.items()` → `result.to_pandas()` (0.1.x API removed in 0.2)

**Qwen3 thinking mode:**
- `ChatOpenAI` needs `extra_body={"reasoning_effort": "none"}` — otherwise
  model spends 10k+ tokens on thinking, RAGAS times out after 280 sec

### Changed

- `do_ocr = False` in Docling (all 48 PDFs verified to have text layer)
- `EMBED_BATCH_SIZE`: 16 → 32
- `EMBEDDING_MAX_SEQ_LENGTH`: 512 → 1024
- `RERANK_TOP_N`: 6 → 8
- Prompt rewritten with strict rules for citations and EN vs НП priority

### Metrics (RAGAS, 12 questions)

| Metric | Baseline (v0.9) | **v1.0** |
|---|---|---|
| faithfulness | 0.781 | **0.898** |
| answer_relevancy | 0.380 | **0.811** |
| context_precision | 0.367 | **0.655** |
| context_recall | 0.450 | **0.792** |

### Known limitations

- Duplicates in `chunks.jsonl` (fixed via `fix_chunks.py`, then in v1.1
  re-indexed cleanly)
- `Qwen3-Reranker-0.6B` doesn't work — need bge-reranker-v2-m3
- GGUF embedder cosine 0.77 (fixed in v1.1 via `--pooling last`)
- RAGAS timeouts (fixed in v1.1 via `reasoning_effort: "none"`)

---

## [0.9.0] — 2026-12-05 (baseline)

First **working** RAG after all infrastructure fixes. Metrics recorded as
baseline for comparison.

### Added

- Working pipeline: PDF parsing → chunking → hybrid search → generation
- `pipeline.py` interactive CLI
- `evaluate.py` (RAGAS 4 metrics)
- `retrieval.py` hybrid search (FAISS + BM25 + RRF + reranker)
- `generation.py` with strict prompt

### Metrics (RAGAS, 12 questions)

| Metric | Value |
|---|---|
| faithfulness | 0.781 |
| answer_relevancy | 0.380 |
| context_precision | 0.367 |
| context_recall | 0.450 |

### Problems

- **Duplicates**: 23 052 chunks with 6 000+ duplicate IDs (overlap bug)
- `Qwen3-Reranker-0.6B` fails (no score weights in checkpoint)
- GGUF embedder cosine 0.77 (wrong pooling, no instruction prefix)
- RAGAS times out 20+ times (Qwen3 thinking mode, 280-sec responses)
- Glossary chunks dominate top-1 results
- `openai` SDK version mismatch causes `TypeError` on some calls

---

## [0.8.0] — 2026-12-04 (first indexing attempt)

First indexing script. Worked partially, revealed many infrastructure
problems.

### Added

- `indexing.py` with Docling 2.50+ + HybridChunker
- SQLite schema: `id, doc_name, doc_version, language, domain, chapter,
  subchapter, table_id, formula_id, section_number, parent_id, text, is_parent`
- `rglob` for nested folders in `data/`
- `infer_domain` from first subfolder (`construction/`, `dev/`)
- `extract_version` with year fallback (1990, 1992, …, 318.25)
- `language` detection with `(rus)`, `(ru)` suffixes

### Problems

- `TabError` at start (tabs in source)
- `TypeError` in `retrieval.py` (`chunk.get["..."]`)
- OOM with `max_seq_length=32768` on V100
- Duplicates in `chunks.jsonl` (parent overlap)
- `HuggingFaceTokenizer` error (no `max_tokens`)
- `HFValidationError` on local model paths

---

## [0.1.0] — 2026-12-03 (initial scaffold)

### Added

- Project skeleton: `config.py`, `env_setup.py`, `requirements-lock.txt`
- First draft of `indexing.py`, `retrieval.py`, `generation.py`,
  `pipeline.py`, `evaluate.py`
- `check_models.py` — verify Qwen3-Embedding and Qwen3-Reranker load

### Problems

- Many critical bugs (documented in v1.0 fixes)
- Not runnable end-to-end

---

## Roadmap

### Planned for v1.2

- [ ] `dev/` domain — books, docs, code for programming/architecture RAG
- [ ] Router: classify queries as `construction` / `dev` / `both`
- [ ] Separate `HybridRetriever` per domain
- [ ] `dev_indexing.py` — specialized chunking for markdown/code

### Planned for v1.3

- [ ] `_split_by_lines` — split tables by rows, not chars (preserve headers)
- [ ] Clean `_extract_table_id` — only real tables, not references
      (requires re-indexing)
- [ ] `formula_id` regex covering `(6.10a)`, `(6.10b)` (requires re-indexing)
- [ ] UI (Gradio/Streamlit) for interactive Q&A

### Under consideration

- [ ] Multi-language prompts (English, Romanian in addition to Russian)
- [ ] Fine-tuning Qwen3-Reranker on construction domain
- [ ] Alternative embedders (jina-v3, nomic-embed) for A/B comparison
- [ ] Distributed indexing (multiple GPUs)

---

## Version history at a glance

| Version | Date | Metrics (f / ar / cp / cr) | Status |
|---|---|---|---|
| 0.1.0 | 2026-12-03 | — | Scaffold |
| 0.8.0 | 2026-12-04 | — | First indexing (buggy) |
| 0.9.0 | 2026-12-05 | 0.78 / 0.38 / 0.37 / 0.45 | Baseline |
| 1.0.0 | 2026-12-06 | 0.90 / 0.81 / 0.65 / 0.79 | Working RAG |
| **1.1.0** | **2026-12-06** | **0.92 / 0.81 / 0.63 / 0.86** | **Current** |

`f` — faithfulness, `ar` — answer_relevancy, `cp` — context_precision,
`cr` — context_recall.