"""
Main RAG pipeline class combining retrieval and generation.
"""
import env_setup  # noqa: F401  ← FIRST, before everything else

from retrieval import HybridRetriever
from generation import Generator


class RAGPipeline:
    """Full RAG pipeline: retrieval → reranking → generation."""

    def __init__(self):
        print("Initializing RAG pipeline...")
        self.retriever = HybridRetriever()
        self.generator = Generator()
        print("✅ Pipeline ready")

    def query(self, question: str, top_k: int = None) -> dict:
        """
        Runs the full cycle: context retrieval and answer generation.
        Returns a dict with the answer and the sources used.
        """
        # 1. Retrieve relevant chunks
        try:
            chunks = self.retriever.search(
                question,
                top_k=top_k
            )

        except Exception as e:

            return {
                "answer": f"Ошибка поиска: {e}",
                "sources": [],
                "context_chunks": [],
            }

        if not chunks:
            return {
                "answer": "По вашему запросу не найдено релевантных фрагментов в базе знаний.",
                "sources": [],
                "context_chunks": [],
            }

        # 2. Generate the answer
        try:
            answer = self.generator.generate(
                question,
                chunks
            )

        except Exception as e:

            answer = f"Ошибка генерации: {e}"

        # 3. Build the list of sources for the report
        sources = []
        seen = set()
        for chunk in chunks:
            key = (chunk["doc_name"], chunk.get("section_number", ""))
            if key not in seen:
                seen.add(key)
                sources.append({
                    "document": chunk["doc_name"],
                    "section": chunk.get("section_number", "N/A"),
                    "version": chunk.get("doc_version", "unknown"),
                    "domain": chunk.get("domain", "construction"),
                })

        return {
            "answer": answer,
            "sources": sources,
            "context_chunks": chunks,
        }


if __name__ == "__main__":
    # Simple interactive mode for testing
    pipeline = RAGPipeline()
    print("\n" + "=" * 60)
    print("RAG system for building codes is ready.")
    print("Enter a question (or 'exit' to quit):")
    print("=" * 60 + "\n")

    while True:
        question = input("❓ Ваш вопрос: ").strip()
        if question.lower() in ("exit", "quit", "q"):
            break
        if not question:
            continue

        print("\n⏳ Searching and generating the answer...")
        result = pipeline.query(question)

        print("\n" + "-" * 60)
        print("📝 ОТВЕТ:")
        print(result["answer"])
        print("\n" + "-" * 60)
        if result["sources"]:
            print("📚 ИСТОЧНИКИ:")
            for s in result["sources"]:
                print(f"  • [{s['domain']}] {s['document']} — раздел {s['section']} (версия: {s['version']})")
        print("-" * 60 + "\n")