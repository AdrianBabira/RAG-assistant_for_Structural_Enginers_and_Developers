"""Проверка установки RAG-системы.

Запуск: python verify_install.py

Все проверки должны быть ✅. Если что-то ❌ — см. секцию Troubleshooting
в README.md или сообщение об ошибке ниже.

Strata — информационная проверка (⏭️/ℹ️), не влияет на exit code:
её нужно останавливать на время индексации (VRAM), поэтому «не запущена» —
это нормальное состояние, а не ошибка.
"""
import env_setup  # noqa: F401  ← ПЕРВЫМ, до всего остального

import sys
from pathlib import Path


def check(name: str, ok: bool, detail: str = "") -> bool:
    mark = "✅" if ok else "❌"
    print(f"  {mark} {name}" + (f" — {detail}" if detail else ""))
    return ok


def main() -> int:
    print("=" * 70)
    print("VERIFY INSTALL — RAG System for Building Codes")
    print("=" * 70)

    ok = True

    # ---------------------------------------------------------------- 1. Python
    print("\n[1] Python")
    ok &= check(
        "Python >= 3.11",
        sys.version_info >= (3, 11),
        sys.version.split()[0],
    )

    # ---------------------------------------------------------------- 2. PyTorch + CUDA
    print("\n[2] PyTorch + CUDA")
    try:
        import torch
        ok &= check("torch import", True, torch.__version__)

        has_cuda = torch.cuda.is_available()
        ok &= check(
            "CUDA available",
            has_cuda,
            torch.cuda.get_device_name(0) if has_cuda else "not available",
        )

        if has_cuda:
            cap = torch.cuda.get_device_capability()
            ok &= check(
                "Compute capability >= 7.0",
                cap[0] >= 7,
                f"({cap[0]}, {cap[1]})",
            )

            # Проверка реальной работы CUDA (не только флага)
            try:
                x = torch.zeros(10, device="cuda")
                y = x + 1
                ok &= check("CUDA compute test", True, f"y[0]={y[0].item()}")
            except Exception as e:
                ok &= check("CUDA compute test", False, str(e)[:80])
    except ImportError as e:
        ok &= check("torch import", False, str(e))

    # ---------------------------------------------------------------- 3. ML stack
    print("\n[3] ML stack")

    try:
        import transformers
        ok &= check(
            "transformers 4.51.x",
            transformers.__version__.startswith("4.51."),
            transformers.__version__,
        )
    except ImportError:
        ok &= check("transformers", False, "not installed")

    try:
        import sentence_transformers
        ok &= check(
            "sentence-transformers 3.4.x",
            sentence_transformers.__version__.startswith("3.4."),
            sentence_transformers.__version__,
        )
    except ImportError:
        ok &= check("sentence-transformers", False, "not installed")

    try:
        import datasets
        major_minor = tuple(int(x) for x in datasets.__version__.split(".")[:2])
        ok &= check(
            "datasets < 5.1",
            major_minor < (5, 1),
            datasets.__version__,
        )
    except ImportError:
        ok &= check("datasets", False, "not installed")

    try:
        import huggingface_hub
        ver = huggingface_hub.__version__
        major = int(ver.split(".")[0])
        ok &= check(
            "huggingface_hub < 1.0",
            major < 1,
            ver,
        )
    except ImportError:
        ok &= check("huggingface_hub", False, "not installed")

    try:
        import llama_cpp
        ok &= check("llama-cpp-python", True, llama_cpp.__version__)
    except ImportError:
        ok &= check("llama-cpp-python", False, "not installed")

    # ---------------------------------------------------------------- 4. Parser + search
    print("\n[4] Parser + search")

    try:
        import docling
        ok &= check("docling", True, getattr(docling, "__version__", "installed"))
    except ImportError:
        ok &= check("docling", False, "not installed")

    try:
        import faiss
        ok &= check("faiss", True, "installed")
    except ImportError:
        ok &= check("faiss", False, "not installed")

    try:
        import rank_bm25
        ok &= check("rank-bm25", True, "installed")
    except ImportError:
        ok &= check("rank-bm25", False, "not installed")

    # ---------------------------------------------------------------- 5. LLM client
    print("\n[5] LLM client")

    try:
        import openai
        ok &= check("openai", True, openai.__version__)
    except ImportError:
        ok &= check("openai", False, "not installed")

    # ---------------------------------------------------------------- 6. RAGAS (optional)
    print("\n[6] RAGAS (optional — only for evaluate.py)")

    try:
        import ragas
        ok &= check("ragas", True, ragas.__version__)
    except ImportError:
        print("  ⏭️  ragas — not installed (only needed for evaluation)")

    # ---------------------------------------------------------------- 7. Models
    print("\n[7] Models")

    import config

    models = [
        ("Qwen3-Embedding-8B (FP16)", config.EMBEDDING_MODEL_NAME),
        ("Qwen3-Embedding-8B-Q8_0.gguf", config.QUERY_EMBEDDING_MODEL),
        ("bge-reranker-v2-m3", config.RERANKER_MODEL_NAME),
    ]

    for name, path in models:
        p = Path(path)
        exists = p.exists()
        size = ""
        if exists:
            if p.is_dir():
                total = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
                size = f"{total / 1024**3:.1f} GB"
            else:
                size = f"{p.stat().st_size / 1024**3:.1f} GB"
        ok &= check(name, exists, f"{path} ({size})" if exists else path)

    # ---------------------------------------------------------------- 8. Indexes
    print("\n[8] Indexes")

    index_files = [
        ("metadata.db", config.DB_PATH),
        ("faiss.index", config.FAISS_INDEX_PATH),
        ("bm25.pkl", config.BM25_INDEX_PATH),
        ("chunks.jsonl", config.CHUNKS_PATH),
        ("child_ids.json", config.INDEX_DIR / "child_ids.json"),
        ("embeddings.npy", config.EMBEDDINGS_PATH),
    ]

    for name, path in index_files:
        p = Path(path)
        exists = p.exists()
        size = f"{p.stat().st_size / 1024**2:.1f} MB" if exists else "missing"
        ok &= check(name, exists, size)

    # Проверка согласованности embeddings ↔ child_ids (критично для инкремента)
    if config.EMBEDDINGS_PATH.exists() and (config.INDEX_DIR / "child_ids.json").exists():
        try:
            import json
            import numpy as np

            emb = np.load(config.EMBEDDINGS_PATH)
            with open(config.INDEX_DIR / "child_ids.json", "r", encoding="utf-8") as f:
                child_ids = json.load(f)

            consistent = emb.shape[0] == len(child_ids)
            ok &= check(
                "embeddings ↔ child_ids consistent",
                consistent,
                f"{emb.shape[0]} vectors vs {len(child_ids)} ids",
            )
        except Exception as e:
            ok &= check("embeddings ↔ child_ids check", False, str(e)[:80])

    # ---------------------------------------------------------------- 9. Strata (informational only)
    print("\n[9] Strata (LLM server) — informational only")

    try:
        import json
        import urllib.request

        url = config.STRATA_BASE_URL.rstrip("/") + "/models"
        with urllib.request.urlopen(url, timeout=5) as r:
            data = json.loads(r.read())
            ids = [m["id"] for m in data.get("data", [])]
            print(f"  ℹ️  Strata running — models: {ids}")

            if config.STRATA_MODEL in ids:
                print(f"  ℹ️  Configured model '{config.STRATA_MODEL}' available")
            else:
                print(f"  ⚠️  Configured model '{config.STRATA_MODEL}' NOT in list")
                print(f"      Available: {ids}")
                print(f"      Fix: update STRATA_MODEL in config.py")
    except Exception as e:
        print(f"  ⏭️  Strata not running ({str(e)[:80]})")
        print(f"      This is OK — start it when you're ready to query:")
        print(f"      • Strata MUST be stopped during indexing.py (VRAM)")
        print(f"      • Strata MUST be running for pipeline.py and evaluate.py")

    # NOTE: no `ok &=` here — Strata is informational only, never fails exit code

    # ---------------------------------------------------------------- Summary
    print("\n" + "=" * 70)
    if ok:
        print("✅ ALL CHECKS PASSED — system is ready to use")
        print("=" * 70)
        print("\nNext steps:")
        print("  python indexing.py     # if data/ has PDFs")
        print("  python pipeline.py     # if indexes/ exist and Strata is running")
        print("  python evaluate.py     # for RAGAS benchmark")
    else:
        print("⚠️  SOME CHECKS FAILED — see ❌ above")
        print("=" * 70)
        print("\nTroubleshooting:")
        print("  - Torch/CUDA errors     → reinstall PyTorch with --index-url .../cu121")
        print("  - Version mismatches    → pip install transformers==4.51.3 sentence-transformers==3.4.0 'datasets<5.1'")
        print("  - Missing embeddings    → python scripts/make_embeddings.py")
        print("  - Strata not responding → start Strata, then check curl http://127.0.0.1:8080/v1/models")
        print("  - Full guide            → see README.md → Troubleshooting")
    print("=" * 70)

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())