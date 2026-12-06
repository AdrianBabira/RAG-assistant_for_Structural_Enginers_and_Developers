"""Извлекает эмбеддинги из существующего FAISS-индекса в embeddings.npy.

Запуск: python make_embeddings.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import env_setup  # noqa: F401

import numpy as np
import faiss

import config


def main():
    print(f"FAISS index: {config.FAISS_INDEX_PATH}")
    if not config.FAISS_INDEX_PATH.exists():
        print("❌ FAISS index not found. Нечего извлекать.")
        return

    idx = faiss.read_index(str(config.FAISS_INDEX_PATH))
    print(f"Vectors: {idx.ntotal}")
    print(f"Dimension: {idx.d}")

    # reconstruct_n(0, nt) — восстанавливает все вектора в порядке вставки
    emb = idx.reconstruct_n(0, idx.ntotal)
    print(f"Extracted: shape={emb.shape}, dtype={emb.dtype}")

    # Проверка с child_ids.json
    import json
    with open(config.INDEX_DIR / "child_ids.json", "r", encoding="utf-8") as f:
        child_ids = json.load(f)
    print(f"child_ids.json: {len(child_ids)} IDs")

    if len(child_ids) != emb.shape[0]:
        print(f"⚠️  Несовпадение: {len(child_ids)} IDs vs {emb.shape[0]} vectors")
        print("   НЕ сохраняем — иначе инкремент сломается.")
        return

    np.save(config.EMBEDDINGS_PATH, emb)
    print(f"✅ Saved: {config.EMBEDDINGS_PATH}")
    print(f"   Size on disk: {config.EMBEDDINGS_PATH.stat().st_size / 1024**2:.1f} MB")


if __name__ == "__main__":
    main()