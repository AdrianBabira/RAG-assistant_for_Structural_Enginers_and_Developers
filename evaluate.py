"""
Evaluating the quality of the RAG pipeline using RAGAS.
"""

import env_setup  # noqa: F401  ← FIRST, before everything else

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="langchain")

import os
import json
from datetime import datetime
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI
from langchain_core.embeddings import Embeddings
from openai import OpenAI
from ragas.llms import llm_factory

import config
from pipeline import RAGPipeline
from gguf_embedding import GGUFEmbeddingModel


# ───────────────────────────────────────────────────────────────────────
# RAGAS answer extraction mode (only for llm_first):
#   "verify_only"    — only "Verification against PDF" section (RECOMMENDED)
#                      Baseline LLM knowledge is NOT in contexts, so faithfulness
#                      would be unfairly penalized if we include it.
#   "confirmed_only" — only ✅ Confirmed + ⚠️ OCR claims (strictest)
#   "full"           — full answer (lowest faithfulness, highest answer_relevancy)
# ───────────────────────────────────────────────────────────────────────
RAGAS_ANSWER_MODE = "verify_only"

# Pipeline query mode:
#   "llm_first"  — LLM + RAG-verify (default)
#   "strict_rag" — PDF context only
#   "llm_only"   — LLM only, no RAG
PIPELINE_MODE = "llm_first"


class LangChainGGUFEmbeddings(Embeddings):
    """Wrapper around GGUFEmbeddingModel for the LangChain Embeddings interface."""

    def __init__(self, model_path: str):
        self._model = GGUFEmbeddingModel(model_path)

    def embed_documents(self, texts):
        vecs = self._model.encode(texts, normalize_embeddings=True)
        return vecs.tolist()

    def embed_query(self, text):
        vecs = self._model.encode([text], normalize_embeddings=True)
        return vecs[0].tolist()


def extract_answer_for_ragas(full_answer: str, pipeline_mode: str) -> str:
    """
    Extract the part of the answer that RAGAS should evaluate.

    For llm_first mode: only "Verification against PDF" section
    (baseline is not in contexts → would unfairly lower faithfulness).
    For strict_rag mode: whole answer is already from PDF.
    For llm_only: full answer (no contexts to verify against).
    """
    if pipeline_mode == "llm_only":
        return full_answer

    if pipeline_mode == "strict_rag":
        return full_answer

    # llm_first — extract verification section
    if RAGAS_ANSWER_MODE == "full":
        return full_answer

    # Support both English and Russian headers
    marker = None
    for m in ("## Verification against PDF", "## Проверка по PDF"):
        if m in full_answer:
            marker = m
            break

    if marker is None:
        # No verification section — fallback to full answer
        return full_answer

    verified = full_answer.split(marker, 1)[1].strip()
    if not verified:
        return full_answer  # empty verification — fallback

    if RAGAS_ANSWER_MODE == "confirmed_only":
        # Keep only lines that start with ✅ or ⚠️
        kept = [ln for ln in verified.split("\n") if ln.strip().startswith(("✅", "⚠️"))]
        if kept:
            return "\n".join(kept)
        return verified

    # verify_only (default)
    return verified


def build_ragas_dataset(golden_set_path: str):
    with open(golden_set_path, "r", encoding="utf-8") as f:
        golden_set = json.load(f)

    pipeline = RAGPipeline()
    data = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": [],
    }

    for i, item in enumerate(golden_set, 1):
        q = item["question"]
        gt = item["ground_truth"]

        print(f"  [{i}/{len(golden_set)}] {q[:80]}...")
        result = pipeline.query(q, mode=PIPELINE_MODE)

        full_answer = result["answer"]
        answer_for_ragas = extract_answer_for_ragas(full_answer, PIPELINE_MODE)

        data["question"].append(q)
        data["answer"].append(answer_for_ragas)
        data["contexts"].append([c["text"] for c in result["context_chunks"]])
        data["ground_truth"].append(gt)

    return Dataset.from_dict(data)


def run_evaluation(golden_set_path: str = "golden_set.json"):
    if not os.path.exists(golden_set_path):
        print(f"File {golden_set_path} not found.")
        return

    print("=" * 60)
    print("RAGAS EVALUATION")
    print("=" * 60)
    print(f"  Pipeline mode:       {PIPELINE_MODE}")
    print(f"  RAGAS answer mode:   {RAGAS_ANSWER_MODE}")
    print(f"  Main model:          {config.STRATA_MODEL}")
    print(f"  Judge model:         {config.STRATA_MODEL}")
    print(f"  Golden set:          {golden_set_path}")
    print("=" * 60 + "\n")

    print("Preparing dataset...")
    dataset = build_ragas_dataset(golden_set_path)
    print(f"\nDataset size: {len(dataset)} questions\n")

    # --- Judge LLM (same model as main pipeline) ---
    # judge_llm = LangchainLLMWrapper(
    #     ChatOpenAI(
    #         base_url=config.STRATA_BASE_URL,
    #         api_key=config.STRATA_API_KEY,
    #         model=config.STRATA_MODEL,
    #         temperature=0.0,
    #         timeout=300,
    #         max_retries=2,
    #         extra_body={
    #             "reasoning_effort": "none",
    #         },
    #     )
    # )

    strata_client = OpenAI(
        base_url=config.STRATA_BASE_URL,
        api_key=config.STRATA_API_KEY,
        timeout=300,
        max_retries=2,
        #
    )

    judge_llm = llm_factory(
        config.STRATA_MODEL,
        client=strata_client,
        max_tokens=122000,  # ← REQUIRED: 1024 по умолчанию обрезает JSON
        extra_body={"reasoning_effort": "none"},
    )

    # --- Embeddings — same as retrieval.py (GGUF) ---
    local_embeddings = LangChainGGUFEmbeddings(config.QUERY_EMBEDDING_MODEL)
    ragas_embeddings = LangchainEmbeddingsWrapper(local_embeddings)

    # --- answer_relevancy: strictness 3 → 1 (Strata doesn't support n>1) ---
    try:
        answer_relevancy.strictness = 1
    except Exception:
        pass

    # --- RunConfig: concurrency and timeout ---
    try:
        from ragas import RunConfig
        run_config = RunConfig(max_workers=1, timeout=600)
    except ImportError:
        run_config = None

    print("Running RAGAS...")
    eval_kwargs = dict(
        dataset=dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
        llm=judge_llm,
        embeddings=ragas_embeddings,
    )
    if run_config is not None:
        eval_kwargs["run_config"] = run_config

    result = evaluate(**eval_kwargs)

    # --- Output results ---
    print("\n" + "=" * 60)
    print("📊 RAGAS EVALUATION RESULTS:")
    print("=" * 60)

    df = None
    try:
        df = result.to_pandas()
        for col in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
            if col in df.columns:
                print(f"  {col:<20}: {df[col].mean():.4f}")
        df.to_csv("ragas_per_question.csv", index=False, encoding="utf-8")
        print("\n💾 Per-question details: ragas_per_question.csv")
    except AttributeError:
        print(result)

    print("=" * 60)

    # --- Save metadata for traceability ---
    meta = {
        "timestamp": datetime.now().isoformat(),
        "pipeline_mode": PIPELINE_MODE,
        "ragas_answer_mode": RAGAS_ANSWER_MODE,
        "model": config.STRATA_MODEL,
        "golden_set": golden_set_path,
        "questions_count": len(dataset),
    }
    if df is not None:
        try:
            meta["scores"] = {
                col: float(df[col].mean())
                for col in ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
                if col in df.columns
            }
        except Exception:
            pass

    with open("ragas_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("💾 Metadata: ragas_meta.json")

    return result


if __name__ == "__main__":
    result = run_evaluation("golden_set.json")
    with open("ragas_raw_result.txt", "w", encoding="utf-8") as f:
        f.write(str(result))
    print("\n💾 Raw result: ragas_raw_result.txt")