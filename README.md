# RAG system for building codes (SNiP/SP, Eurocode, ACI, BS)

A fully local RAG system for searching and citing regulatory documents.
Works offline: PDF parsing → hierarchical chunking → hybrid search (FAISS+BM25+RRF)
→ reranking → generation via Strata.

**Version:** 1.1
**Date:** 2026-12-06
**Author:** Babira Adrian Valeriu (adrianbabira@gmail.com)
**License:** MIT (code only — see [Legal notice](#-legal-notice) below)

---

## ⚠️ Legal notice

**This repository contains code only.** It does **NOT** include:

- PDF documents (SNiP/SP, Eurocodes, ACI, BS, etc.)
- Pre-built indexes (FAISS, BM25, `embeddings.npy`, `chunks.jsonl`)
- Model weights (`Qwen3-Embedding-8B`, `bge-reranker-v2-m3`)

**Why?** Eurocodes (BSI/CEN) and ACI 318 are protected by copyright and explicitly
forbid redistribution and derivative works. Publishing indexes built from these
documents may constitute copyright infringement. Indexes are **derived works** —
they must be built locally by each user from documents they legally own.

**What you can do:**
- ✅ Download the code, put your **own** PDFs in `data/`, run `indexing.py`
- ✅ Use the system privately for your own research/work
- ❌ Do **not** redistribute indexes built from copyrighted norms
- ❌ Do **not** commit PDFs to forks or PRs

If you believe content in this repo infringes your rights, contact the author — it
will be removed promptly.

---

## 📊 Quality (RAGAS benchmark)

Tested on a 14-question benchmark covering EN 1990, 1991, 1992, 1993, 1998, 1999
and ACI 318. Questions include factual lookups ("γ_G for permanent actions in
EN 1990"), table lookups ("classes in Table 3.1 EN 1992"), and conceptual
questions ("types of design situations").

| Metric | Baseline (v0.9) | v1.0 (12 q) | **v1.1 (14 q)** |
|---|---|---|---|
| faithfulness | 0.781 | 0.898 | **0.918** |
| answer_relevancy | 0.380 | 0.811 | **0.808** |
| context_precision | 0.367 | 0.655 | **0.626** |
| context_recall | 0.450 | 0.792 | **0.857** |

- **Baseline** — first working RAG (no dedup, no glossary filter, broken embedder)
- **v1.0** — after dedup, GGUF pooling fix, boilerplate filter, prompt rewrite
- **v1.1** — after table lookup, parent restoration, extended SKIP_MARKERS

The small precision drop (0.655 → 0.626) is a deliberate trade-off: table lookup
brings more candidate chunks, improving recall by +0.065 (fewer "no answer"
responses) at the cost of ~0.03 precision. For regulatory search, recall matters
more — better to include one extra chunk than to miss the right one.

---

## 🏗️ Architecture

**Stage 1 — Indexing** (`indexing.py`, runs offline):

```
data/*.pdf  →  Docling  →  HybridChunker  →  Qwen3-Embedding-8B (FP16, GPU)
(new PDFs)     (GPU)       parent/child        ↓
                                                FAISS + BM25 + embeddings.npy
                                                (in indexes/)
            →  data_indexed/*.pdf  (processed PDFs moved here automatically)
```

**Stage 2 — Queries** (`pipeline.py`):

```
question  →  Qwen3-Embedding-8B-Q8_0 (CPU, GGUF)
              ↓
         FAISS top-30  +  BM25 top-30  →  RRF
              ↓
         bge-reranker-v2-m3 (CPU, top-20 → top-8)
              ↓
         boilerplate / glossary filter (SKIP_MARKERS)
              ↓
         [table lookup: if "table X.Y" in query — direct boost]
              ↓
         parents (for context) / children (for tables)
              ↓
         Strata LLM (qwen3.8-flash-next-iq3_s)
              ↓
         answer with citations
```

### Key components

| Stage | Component | Notes |
|---|---|---|
| Parsing | Docling 2.50+, `do_ocr=False` | All 48 PDFs verified to have text layer |
| Chunking | `HybridChunker` | child 384 tokens, parent 1024 tokens |
| Embeddings | Qwen3-Embedding-8B FP16 | 4096 dim, `max_seq_length=1024` |
| Vector index | FAISS `IndexFlatIP` | ~80 MB per 11k chunks |
| Text index | `rank_bm25.BM25Okapi` | ~22 MB per 11k chunks |
| Reranker | bge-reranker-v2-m3 | multilingual, handles RU/EN well |
| LLM | Strata + Qwen3.8-Flash-Next-IQ3_S | OpenAI-compatible API |

---

## 💻 Requirements

| Component | Minimum |
|---|---|
| OS | Windows 10/11 Pro (Linux also works) |
| CPU | 8 cores (i7-10700+ recommended) |
| RAM | 32 GB (64 GB recommended for 8B models) |
| GPU | NVIDIA Tesla V100 32GB (or equivalent with ≥16 GB VRAM) |
| CUDA | 12.0+ |
| Python | 3.11 |
| Disk | 30 GB (models + indexes + PDFs) |

### External dependencies

- **Strata** — LLM server with OpenAI-compatible API.
  Must be running on `http://127.0.0.1:8080/v1` serving `qwen3.8-flash-next-iq3_s`.
  Alternatives: vLLM, llama.cpp server, LM Studio — any OpenAI-compatible runtime
  will work; adjust `STRATA_BASE_URL` in `config.py` if the URL differs.

- **Models** (download from HuggingFace to `models/`):
  - `Qwen/Qwen3-Embedding-8B` — FP16, ~16 GB (for indexing)
  - `Qwen/Qwen3-Embedding-8B-Q8_0.gguf` — ~8.5 GB (for queries)
  - `BAAI/bge-reranker-v2-m3` — ~570 MB (for reranking)

---

## 🚀 Installation

### 1. Python dependencies

```powershell
python -m venv .venv
.venv\Scripts\activate

# PyTorch with CUDA 12.1 (NOT the CPU version!)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

## Installation

# Standard install (recommended):
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# Exact reproducibility (if something breaks):
pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

**Important:** `torch` is installed separately with `--index-url .../cu121`.
A plain `pip install torch` installs the **CPU-only** build — CUDA will not work.

### 2. Verify installation

```powershell
python verify_install.py
```

All checks should be ✅. If not, see [Troubleshooting](#-troubleshooting).

### 3. Download models

Place into `models/`:
- `Qwen3-Embedding-8B/` (full directory with config.json, model.safetensors, etc.)
- `Qwen3-Embedding-8B-Q8_0.gguf`
- `bge-reranker-v2-m3/` (full directory)

### 4. Start Strata

Make sure Strata is running and the model is loaded:

```powershell
curl http://127.0.0.1:8080/v1/models
```

Should return `{"data": [{"id": "qwen3.8-flash-next-iq3_s", ...}]}`.
If the model id differs, update `STRATA_MODEL` in `config.py`.

---

## 📁 Project structure

```
RAG_Structural_Engineering/
├── indexing.py               # Incremental PDF indexing
├── retrieval.py              # Hybrid search + reranking + table lookup
├── generation.py             # Prompt + LLM call
├── pipeline.py               # CLI for queries
├── evaluate.py               # RAGAS evaluation
├── config.py                 # All settings in one place
├── env_setup.py              # UTF-8 + CPU threads setup
├── gguf_embedding.py         # GGUF adapter (llama.cpp)
├── verify_install.py         # Self-check
│
├── golden_set.json           # 14 benchmark questions (no copyrighted content)
├── requirements.txt
├── README.md
├── CHANGELOG.md
├── LICENSE                   # MIT for code only
├── .gitignore
│
├── scripts/                  # Utilities (regular use)
│   ├── check_index.py        # Diagnose index after re-indexing
│   ├── check_pdf_text.py     # Verify PDFs have text layer (before do_ocr=False)
│   ├── inspect_chunks.py     # Sample chunks to inspect quality
│   └── make_embeddings.py    # Recover embeddings.npy from existing FAISS
│
├── _oneoff/                  # One-off scripts (rare use)
│   ├── fix_chunks.py         # Deduplicate chunks + rebuild FAISS
│   ├── embed_only.py         # Rebuild indexes without re-parsing PDFs
│   └── inspect_lengths_of_chunks.py
│
├── data/                     # ← Put NEW PDFs here (not committed)
├── data_indexed/             # ← Processed PDFs (moved automatically, not committed)
├── indexes/                  # ← Built indexes (not committed)
│   ├── metadata.db
│   ├── faiss.index
│   ├── bm25.pkl
│   ├── chunks.jsonl
│   ├── child_ids.json
│   └── embeddings.npy        # CRITICAL for incremental indexing
│
├── models/                   # ← Model weights (not committed)
└── _archive/                 # ← Old logs (not committed)
```

---

## 🎯 Usage

### First-time indexing

```powershell
# 1. Put PDFs into data/ (e.g. data/construction/Eurocodes/2/en.1992.1.1.2004.pdf)
# 2. Stop Strata to free VRAM (indexing needs ~24 GB)
# 3. Run indexing
python indexing.py

# 4. Start Strata back
```

**Time:** ~2 h for 48 PDFs / 187 MB on V100 (20 min parsing + 1.8 h embedding).
The PDFs are automatically moved to `data_indexed/` after processing.

### Incremental indexing (new PDFs)

```powershell
# 1. Put new PDFs into data/
# 2. Stop Strata
python indexing.py
# 3. Start Strata back
```

`indexing.py` will:
- Detect **only new** PDFs (via mtime + presence in `data_indexed/`)
- Parse them and **append** to existing indexes
- Generate embeddings **only for new chunks** (old ones loaded from `embeddings.npy`)
- Move processed PDFs to `data_indexed/`

**Time:** ~2–5 min per new PDF.

### Rebuild from scratch

```python
# config.py
REBUILD_FROM_SCRATCH = True
```

```powershell
python indexing.py   # rebuilds from data/ + data_indexed/
```

When to rebuild:
- Changed `CHILD_CHUNK_MAX_TOKENS`, `PARENT_CHUNK_MAX_TOKENS`, `MAX_CHILD_CHARS`
- Changed `EMBEDDING_MODEL_NAME` (vectors become incompatible)
- Deleted PDFs from `data_indexed/`

### Queries

```powershell
# Strata must be running
python pipeline.py
```

Example interaction:

```
❓ Ваш вопрос: Какие классы прочности приведены в таблице 3.1 EN 1992?

⏳ Поиск и генерация ответа...

📝 ОТВЕТ:
В таблице 3.1 EN 1992-1-1 приведены классы: C12/15, C16/20, C20/25,
C25/30, C30/37, C35/45, C40/50, C45/55, C50/60, C55/67, C60/75,
C70/85, C80/95, C90/105...

📚 ИСТОЧНИКИ:
  • [construction] construction/Eurocodes/2/en.1992.1.1.2004 — раздел 3.1.2 Strength (версия: 1992)
```

### Evaluation

```powershell
# 1. Start llama-server with correct pooling (separate terminal)
llama-server -m "models\Qwen3-Embedding-8B-Q8_0.gguf" ^
  --embedding --pooling last -c 8192 --port 8081

# 2. Run evaluation
python evaluate.py
```

Outputs: `ragas_per_question.csv`, `ragas_raw_result.txt`.
Time: ~40 min for 14 questions × 4 metrics × ~40 sec per call.

---

## 🔧 Configuration (`config.py`)

Key parameters:

```python
# Chunking
CHILD_CHUNK_MAX_TOKENS = 384
PARENT_CHUNK_MAX_TOKENS = 1024
MAX_CHILD_CHARS = 2000               # split oversized chunks by chars

# Search
VECTOR_TOP_K = 30
BM25_TOP_K = 30
RERANK_CANDIDATES = 20
RERANK_TOP_N = 8
RRF_K = 60

# Embeddings
EMBEDDING_MAX_SEQ_LENGTH = 1024
EMBED_BATCH_SIZE = 32
```

---

## 🩺 Troubleshooting

### `Torch not compiled with CUDA enabled`
Installed CPU build. Reinstall:
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### `[transformers] Disabling PyTorch because PyTorch >= 2.6 is required but found 2.5.1+cu121`
Library version mismatch. Downgrade:
```powershell
pip install transformers==4.51.3 sentence-transformers==3.4.0 "datasets<5.1"
```

### `Cannot import name 'BucketNotFoundError' from 'huggingface_hub.errors'`
```powershell
pip install "datasets<5.1"
```

### `CUDA out of memory` during indexing
Stop Strata first (`strata stop`). Or reduce batch size:
```python
EMBED_BATCH_SIZE = 16   # was 32
```

### `The model 'X' is not loaded; currently serving 'Y'`
Update `STRATA_MODEL` in `config.py` to match:
```powershell
curl http://127.0.0.1:8080/v1/models
```

### RAGAS takes 3+ minutes per call
Qwen3 thinking mode is ON. Make sure `evaluate.py` has:
```python
extra_body={"reasoning_effort": "none"}
```

### Incremental indexing triggers full rebuild
`embeddings.npy` is missing (likely because the index was built before v1.1).
Recover it:
```powershell
python scripts/make_embeddings.py
```

### `UnicodeEncodeError: 'charmap' codec ...`
`env_setup.py` must be imported **first** in every entry point:
```python
import env_setup  # noqa: F401  ← first import
```

---

## 📋 Known limitations

1. **`context_precision = 0.63`** — adjacent chunks (preamble, scope) sometimes
   appear in top-8. Filtered by `SKIP_MARKERS`, but not perfect.
2. **`formula_id` coverage ~5%** — regex catches `(6.10)` but not `(6.10a)` with
   letter suffix. Fix requires re-indexing.
3. **`table_id` coverage ~9%** — extracts from first 500 chars of chunk; long
   tables split across chunks lose their ID. Fix requires `_split_by_lines`.
4. **Giant tables (>2000 chars)** split by char, not by line — headers may not
   repeat in each part.
5. **Strata and indexing can't run simultaneously** — 8B FP16 (16 GB) + 35B Q8_0
   (31 GB) > 32 GB VRAM.
6. **V100 reaches 81°C under full load** — close to throttle (85°C). Check airflow.

---

## 🤝 Contributing

Issues and pull requests are welcome. Please:

- **Do not commit PDFs** or indexes to PRs — CI will reject them
- **Do not include copyrighted content** in issues/screenshots
- Include your `verify_install.py` output for installation issues
- Provide the full error traceback for bugs

---

## 📄 License

**MIT License** — applies to the **source code only**.

```
MIT License

Copyright (c) 2026 Babira Adrian Valeriu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

**The MIT license does NOT apply to:**
- PDFs (SNiP/SP, Eurocodes, ACI, BS) — protected by their respective publishers
- Model weights (Qwen3-Embedding, bge-reranker) — governed by their HF licenses
  (Qwen3-Embedding is Apache 2.0, bge-reranker is MIT)
- Any indexes built from copyrighted documents — must be built locally by users

See [Legal notice](#-legal-notice) for details.

---

## 🙏 Acknowledgments

- [Docling](https://github.com/DS4SD/docling) — PDF parsing
- [Qwen3-Embedding](https://huggingface.co/Qwen) — multilingual embeddings
- [BAAI bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) — reranking
- [RAGAS](https://github.com/explodinggradients/ragas) — evaluation framework