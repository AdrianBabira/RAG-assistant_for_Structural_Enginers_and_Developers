"""
Перегенерация FAISS + BM25 индексов из готового chunks.jsonl.
НЕ трогает PDF-парсинг. Использовать после фикса max_seq_length
или при обновлении модели эмбеддингов.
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
    """То же, что Indexer._tokenize."""
    text = text.lower()
    return re.findall(r"[\wø∅γφλμ]+(?:[./_\-][\wø∅γφλμ]+)*", text)


def main():
    # 1. Загружаем готовые чанки
    print(f"📂 Загрузка чанков из {config.CHUNKS_PATH}...")
    all_chunks = []
    with open(config.CHUNKS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            all_chunks.append(json.loads(line))
    print(f"   Всего чанков: {len(all_chunks)}")

    # 2. Только дочерние — по ним строим индексы
    child_chunks = [
        c for c in all_chunks
        if not c["is_parent"] and c["text"].strip()
    ]
    print(f"   Дочерних чанков: {len(child_chunks)}")

    if not child_chunks:
        print("❌ Нет дочерних чанков")
        return

    # 3. Диагностика длин — показать, сколько проблемных
    lengths = [len(c["text"]) for c in child_chunks]
    print(f"   Длины: min={min(lengths)}, max={max(lengths)}, "
          f"avg={sum(lengths) // len(lengths)}")
    huge = sum(1 for l in lengths if l > 10000)
    if huge:
        print(f"   ⚠️  Чанков длиннее 10 000 символов: {huge}")

    # 4. Загружаем эмбеддер с правильным max_seq_length
    embedder = SentenceTransformer(
        config.EMBEDDING_MODEL_NAME,
        device=config.indexing_device,
        model_kwargs=config.torch_dtype,
    )
    embedder.max_seq_length = config.EMBEDDING_MAX_SEQ_LENGTH
    print(f"🖥️  Эмбеддер: device={embedder.device}, "
          f"max_seq_length={embedder.max_seq_length}")

    # 5. Генерируем эмбеддинги
    texts = [c["text"] for c in child_chunks]
    print(f"🧠 Генерация эмбеддингов для {len(texts)} чанков...")
    embeddings = embedder.encode(
        texts,
        batch_size=config.EMBED_BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    embeddings = np.array(embeddings).astype("float32")
    print(f"   Размерность: {embeddings.shape}")

    # 6. FAISS
    dimension = embeddings.shape[1]
    faiss_index = faiss.IndexFlatIP(dimension)
    faiss_index.add(embeddings)
    faiss.write_index(faiss_index, str(config.FAISS_INDEX_PATH))
    print(f"✅ FAISS: {faiss_index.ntotal} векторов")

    # 7. BM25
    tokenized_corpus = [tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenized_corpus)
    with open(config.BM25_INDEX_PATH, "wb") as f:
        pickle.dump(bm25, f)
    print(f"✅ BM25: {len(tokenized_corpus)} документов")

    # 8. Порядок ID
    with open(config.INDEX_DIR / "child_ids.json", "w", encoding="utf-8") as f:
        json.dump([c["id"] for c in child_chunks], f, ensure_ascii=False)
    print(f"✅ child_ids.json сохранён")


if __name__ == "__main__":
    main()