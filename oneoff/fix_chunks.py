"""
Дедупликация chunks.jsonl по ID + пересборка FAISS/BM25/child_ids.
PDF НЕ перепарсиваются. Запуск: python fix_chunks.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import env_setup  # noqa: F401

import json
import pickle
import re

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

import config


def tokenize(text: str):
    return re.findall(r"[\wø∅γφλμ]+(?:[./_\-][\wø∅γφλμ]+)*", text.lower())


def main():
    # 1. Загрузка + дедупликация (last wins)
    print(f"📂 Загрузка {config.CHUNKS_PATH}...")
    chunks_by_id = {}
    with open(config.CHUNKS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            chunks_by_id[c["id"]] = c
    chunks = list(chunks_by_id.values())
    print(f"   Уникальных: {len(chunks)}")

    # 2. Бэкап + перезапись
    backup = config.CHUNKS_PATH.with_suffix(".jsonl.bak")
    if not backup.exists():
        config.CHUNKS_PATH.rename(backup)
        print(f"   Бэкап: {backup.name}")
    with open(config.CHUNKS_PATH, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"💾 Перезаписано: {config.CHUNKS_PATH}")

    # 3. Дети
    children = [c for c in chunks if not c["is_parent"] and c["text"].strip()]
    print(f"   Children: {len(children)}")

    # 4. Эмбеддинги
    embedder = SentenceTransformer(
        config.EMBEDDING_MODEL_NAME,
        device=config.indexing_device,
        model_kwargs=config.torch_dtype,
    )
    embedder.max_seq_length = config.EMBEDDING_MAX_SEQ_LENGTH
    print(f"🖥️  Эмбеддер: {embedder.device}, max_seq_length={embedder.max_seq_length}")

    texts = [c["text"] for c in children]
    print(f"🧠 Эмбеддинги для {len(texts)} чанков...")
    embeddings = embedder.encode(
        texts,
        batch_size=config.EMBED_BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    embeddings = np.array(embeddings).astype("float32")

    # 5. FAISS
    faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
    faiss_index.add(embeddings)
    faiss.write_index(faiss_index, str(config.FAISS_INDEX_PATH))
    print(f"✅ FAISS: {faiss_index.ntotal}")

    # 6. BM25
    bm25 = BM25Okapi([tokenize(t) for t in texts])
    with open(config.BM25_INDEX_PATH, "wb") as f:
        pickle.dump(bm25, f)
    print(f"✅ BM25: {len(texts)}")

    # 7. child_ids
    with open(config.INDEX_DIR / "child_ids.json", "w", encoding="utf-8") as f:
        json.dump([c["id"] for c in children], f, ensure_ascii=False)
    print(f"✅ child_ids.json")


if __name__ == "__main__":
    main()