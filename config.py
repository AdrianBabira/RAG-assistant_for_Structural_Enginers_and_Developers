"""
Centralized configuration of the RAG pipeline for building codes.
"""


import os
from pathlib import Path

import torch


# --- Paths ---
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DATA_INDEXED_DIR = BASE_DIR / "data_indexed"   # NEW: processed PDFs are moved here
INDEX_DIR = BASE_DIR / "indexes"

DB_PATH = INDEX_DIR / "metadata.db"
FAISS_INDEX_PATH = INDEX_DIR / "faiss.index"
BM25_INDEX_PATH = INDEX_DIR / "bm25.pkl"
CHUNKS_PATH = INDEX_DIR / "chunks.jsonl"
EMBEDDINGS_PATH = INDEX_DIR / "embeddings.npy"   # NEW: all child vectors

# Create directories
for d in [DATA_DIR, DATA_INDEXED_DIR, INDEX_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# --- Incremental indexing ---
REBUILD_FROM_SCRATCH = False
# False — incremental (only new PDFs)
# True  — rebuild ALL PDFs from data/ + data_indexed/ (e.g., after changing CHILD_CHUNK_MAX_TOKENS)

# --- Models ---

# Embeddings (RU/EN)
EMBEDDING_MODEL_NAME = r"models\Qwen3-Embedding-8B"

QUERY_EMBEDDING_MODEL = (
    r"models\Qwen3-Embedding-8B-Q8_0.gguf"
)

# Reranker
# RERANKER_MODEL_NAME = r"models\Qwen3-Reranker-0.6B"
RERANKER_MODEL_NAME = r"models\bge-reranker-v2-m3"

# --- Strata (LLM) ---
STRATA_BASE_URL = os.getenv(
    "STRATA_BASE_URL",
    "http://127.0.0.1:8080/v1"
)

STRATA_API_KEY = os.getenv(
    "STRATA_API_KEY",
    "none"
)

# Model name in Strata
# STRATA_MODEL = os.getenv(
#     "STRATA_MODEL",
#     "qwen3.8-flash-next-iq3_xxs"
# )
# STRATA_MODEL = os.getenv("STRATA_MODEL", "qwen3.8-flash-next-iq3_s")
STRATA_MODEL = os.getenv("STRATA_MODEL", "qwen3.6-35b-a3b-q8_0")

# --- Chunking parameters ---

CHILD_CHUNK_MAX_TOKENS = 384
PARENT_CHUNK_MAX_TOKENS = 1024

MAX_CHILD_CHARS = 2000

RERANK_CANDIDATES = 20
MAX_CONTEXT_CHARS = 25000

# --- Search parameters ---

VECTOR_TOP_K = 30
BM25_TOP_K = 30

RRF_K = 60

RERANK_TOP_N = 8

# --- Generation parameters ---

LLM_TEMPERATURE = 0.2
LLM_MAX_TOKENS = 131072

EMBED_BATCH_SIZE = 32
RERANK_BATCH_SIZE = 8

EMBEDDING_MODEL_MAX_TOKENS = 32768

# in the "# --- Models ---" block
EMBEDDING_MAX_SEQ_LENGTH = 1024     # truncate chunks to 512 tokens

indexing_device = "cuda"  # cpu or cuda

if indexing_device == "cpu":
    torch_dtype = {"torch_dtype": torch.float32}
else:
    torch_dtype = {"torch_dtype": torch.float16}