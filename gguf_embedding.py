from llama_cpp import Llama, LLAMA_POOLING_TYPE_LAST
import numpy as np

class GGUFEmbeddingModel:
    def __init__(self, model_path, n_ctx=8192, n_threads=8):
        self.model = Llama(
            model_path=model_path,
            embedding=True,
            n_gpu_layers=0,
            verbose=False,
            n_threads=n_threads,
            n_ctx=n_ctx,
            pooling_type=LLAMA_POOLING_TYPE_LAST,  # ✅ Critically important: last-token pooling
        )
        # Default task for search queries
        self.default_task = "Given a web search query, retrieve relevant passages that answer the query"

    def encode(self, texts, normalize_embeddings=True, is_query=False, task=None, **kwargs):
        if isinstance(texts, str):
            texts = [texts]

        result = []
        for text in texts:
            # For queries, prepend the instruction; for documents, do not
            if is_query:
                current_task = task or self.default_task
                formatted_text = f"Instruct: {current_task}\nQuery: {text}"
            else:
                formatted_text = text

            # llama_cpp will automatically apply last-token pooling,
            # since we set pooling_type at initialization
            vec = self.model.embed(formatted_text)
            vec = np.array(vec, dtype=np.float32)

            if normalize_embeddings:
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec /= norm

            result.append(vec)

        return np.array(result, dtype=np.float32)