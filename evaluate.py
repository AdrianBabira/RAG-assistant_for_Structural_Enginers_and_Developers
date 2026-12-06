"""
Evaluating the quality of the RAG pipeline using RAGAS.
"""

import env_setup  # noqa: F401  ← FIRST, before everything else

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="langchain")

import os
import json
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI
from langchain_core.embeddings import Embeddings

import config
from pipeline import RAGPipeline
from gguf_embedding import GGUFEmbeddingModel


# ───────────────────────────────────────────────────────────────────────
# Adapter: GGUFEmbeddingModel → LangChain Embeddings (for RAGAS)
# ───────────────────────────────────────────────────────────────────────
class LangChainGGUFEmbeddings(Embeddings):
    """Wrapper around GGUFEmbeddingModel for the LangChain Embeddings interface."""

    def __init__(self, model_path: str):
        self._model = GGUFEmbeddingModel(model_path)

    def embed_documents(self, texts):
        # encode() returns np.ndarray (N, D) — LangChain expects list[list[float]]
        vecs = self._model.encode(texts, normalize_embeddings=True)
        return vecs.tolist()

    def embed_query(self, text):
        vecs = self._model.encode([text], normalize_embeddings=True)
        return vecs[0].tolist()


def build_ragas_dataset(golden_set_path: str):
    """Loads golden_set and runs it through the pipeline."""
    with open(golden_set_path, "r", encoding="utf-8") as f:
        golden_set = json.load(f)

    pipeline = RAGPipeline()
    data = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": [],
    }

    for item in golden_set:
        q = item["question"]
        gt = item["ground_truth"]
        result = pipeline.query(q)
        data["question"].append(q)
        data["answer"].append(result["answer"])
        data["contexts"].append([c["text"] for c in result["context_chunks"]])
        data["ground_truth"].append(gt)

    return Dataset.from_dict(data)


def run_evaluation(golden_set_path: str = "golden_set.json"):
    if not os.path.exists(golden_set_path):
        print(f"File {golden_set_path} not found.")
        return

    print("Preparing dataset...")
    dataset = build_ragas_dataset(golden_set_path)

    # --- Judge LLM (Strata) with thinking disabled ---
    judge_llm = LangchainLLMWrapper(
        ChatOpenAI(
            base_url=config.STRATA_BASE_URL,
            api_key=config.STRATA_API_KEY,
            model=config.STRATA_MODEL,
            temperature=0.0,
            timeout=300,
            max_retries=2,
            extra_body={
                # Main method for Qwen3
                # "chat_template_kwargs": {"enable_thinking": False},
                # Extra safeguard — in case Strata understands reasoning_effort
                "reasoning_effort": "none",
            },
        )
    )

    # --- Embeddings — the same as in retrieval.py (GGUF) ---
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

    printed = False
    try:
        df = result.to_pandas()
        for col in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
            if col in df.columns:
                print(f"  {col:<20}: {df[col].mean():.4f}")
        df.to_csv("ragas_per_question.csv", index=False, encoding="utf-8")
        print("\n💾 Per-question details: ragas_per_question.csv")
        printed = True
    except AttributeError:
        pass

    if not printed:
        print(result)

    print("=" * 60)
    return result


if __name__ == "__main__":
    result = run_evaluation("golden_set.json")
    with open("ragas_raw_result.txt", "w", encoding="utf-8") as f:
        f.write(str(result))
    print("\n💾 Raw result: ragas_raw_result.txt")



# """
# Evaluating the quality of the RAG pipeline using RAGAS.
# """
#
# import env_setup  # noqa: F401  ← FIRST, before everything else
#
# import warnings
# warnings.filterwarnings("ignore", category=DeprecationWarning)
# warnings.filterwarnings("ignore", category=UserWarning, module="langchain")
# import os
#
# import json
# from datasets import Dataset
# from ragas import evaluate
# from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
# from ragas.llms import LangchainLLMWrapper
# from ragas.embeddings import LangchainEmbeddingsWrapper
# from langchain_openai import ChatOpenAI, OpenAIEmbeddings
#
# import config
# from pipeline import RAGPipeline
#
#
# def build_ragas_dataset(golden_set_path: str):
#     """
#     Loads the reference question set and runs it through the pipeline.
#     golden_set.json format: [{"question": "...", "ground_truth": "..."}]
#     """
#     with open(golden_set_path, "r", encoding="utf-8") as f:
#         golden_set = json.load(f)
#
#     pipeline = RAGPipeline()
#     data = {
#         "question": [],
#         "answer": [],
#         "contexts": [],
#         "ground_truth": [],
#     }
#
#     for item in golden_set:
#         q = item["question"]
#         gt = item["ground_truth"]
#         result = pipeline.query(q)
#         data["question"].append(q)
#         data["answer"].append(result["answer"])
#         data["contexts"].append([c["text"] for c in result["context_chunks"]])
#         data["ground_truth"].append(gt)
#
#     return Dataset.from_dict(data)
#
#
# def run_evaluation(golden_set_path: str = "golden_set.json"):
#     if not os.path.exists(golden_set_path):
#         print(f"File {golden_set_path} not found.")
#         return
#
#     print("Preparing dataset...")
#     dataset = build_ragas_dataset(golden_set_path)
#
#     # --- Judge LLM (Strata) with a large timeout and retries ---
#     judge_llm = LangchainLLMWrapper(
#         ChatOpenAI(
#             base_url=config.STRATA_BASE_URL,
#             api_key=config.STRATA_API_KEY,
#             model=config.STRATA_MODEL,
#             temperature=0.0,
#             timeout=300,
#             max_retries=2,
#             extra_body={
#                 "reasoning_effort": "none"
#             }
#         )
#     )
#
#     # --- Embeddings for answer_relevancy ---
#     from langchain_community.embeddings import HuggingFaceEmbeddings
#     local_embeddings = HuggingFaceEmbeddings(
#         model_name=config.EMBEDDING_MODEL_NAME,
#         model_kwargs={"device": "cpu"},
#         encode_kwargs={"normalize_embeddings": True},
#     )
#     ragas_embeddings = LangchainEmbeddingsWrapper(local_embeddings)
#
#     # --- Lower answer_relevancy strictness: 3 → 1 (Strata doesn't support n>1) ---
#     try:
#         answer_relevancy.strictness = 1
#     except Exception:
#         pass  # if the version doesn't allow it
#
#     # --- RunConfig: limit concurrency and raise timeout ---
#     try:
#         from ragas import RunConfig
#         run_config = RunConfig(
#             max_workers=1,     # only 2 parallel requests
#             timeout=600,       # 10 minutes per task
#         )
#     except ImportError:
#         run_config = None
#
#     # --- Run ---
#     print("Running RAGAS... (may take 15–30 minutes due to sequential requests)")
#     eval_kwargs = dict(
#         dataset=dataset,
#         metrics=[
#             faithfulness,
#             answer_relevancy,
#             context_precision,
#             context_recall,
#         ],
#         llm=judge_llm,
#         embeddings=ragas_embeddings,
#     )
#     if run_config is not None:
#         eval_kwargs["run_config"] = run_config
#
#     result = evaluate(**eval_kwargs)
#
#     # --- Output results: 0.2.x (to_pandas) + fallback for 0.1.x ---
#     print("\n" + "=" * 60)
#     print("📊 RAGAS EVALUATION RESULTS:")
#     print("=" * 60)
#
#     printed = False
#     try:
#         df = result.to_pandas()
#         # Brief output of metric averages
#         for col in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
#             if col in df.columns:
#                 print(f"  {col:<20}: {df[col].mean():.4f}")
#         # Per-question details — save to CSV
#         df.to_csv("ragas_per_question.csv", index=False, encoding="utf-8")
#         print("\n💾 Per-question details saved to ragas_per_question.csv")
#         printed = True
#     except AttributeError:
#         pass
#
#     if not printed:
#         # Fallback: repr (works in all versions)
#         print(result)
#
#     print("=" * 60)
#     return result
#
# if __name__ == "__main__":
#     result = run_evaluation("golden_set_small.json")
#     # Also write to file
#     with open("ragas_raw_result.txt", "w", encoding="utf-8") as f:
#         f.write(str(result))
#     print("\n💾 Raw result: ragas_raw_result.txt")