"""
Unified environment setup for all entry-points of the RAG pipeline.

Usage:
    import env_setup  # MUST be the very first import
"""

import os

# --- CPU threads ---
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# --- HuggingFace ---
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
# Do NOT enable HF_HUB_OFFLINE — Docling needs to download its layout models on 1st run

# --- Disable tqdm (cleaner logs, smaller file) ---
os.environ["TQDM_DISABLE"] = "1"

# --- UTF-8 for stdout/stderr (otherwise emoji and Cyrillic will crash on cp1251) ---
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# --- CUDA memory allocator ---
# expandable_segments поддерживается только на Linux;
# на Windows игнорируется с warning'ом.
if sys.platform != "win32":
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# --- PyTorch setup ---
import torch
torch.set_num_threads(8)