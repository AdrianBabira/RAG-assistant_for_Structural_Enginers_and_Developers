"""
Main RAG pipeline class combining retrieval and generation.
"""
import env_setup  # noqa: F401  ← FIRST, before everything else

from retrieval import HybridRetriever
from generation import Generator


class RAGPipeline:
    def __init__(self):
        print("Initializing RAG pipeline...")
        self.retriever = HybridRetriever()
        self.generator = Generator()
        print("✅ Pipeline ready")

    def query(self, question: str, top_k: int = None, mode: str = "llm_first") -> dict:
        """
        mode:
          "llm_first"  — LLM + RAG-verify (default, recommended)
          "strict_rag" — PDF context only (for legal precision)
          "llm_only"   — LLM only, no RAG (baseline for comparison)
        """
        if mode not in ("llm_first", "strict_rag", "llm_only"):
            return {
                "answer": f"❌ Unknown mode: {mode}. Allowed: llm_first, strict_rag, llm_only",
                "sources": [],
                "context_chunks": [],
                "mode": mode,
            }

        # --- 1. Retrieval ---
        if mode == "llm_only":
            chunks = []
        else:
            try:
                chunks = self.retriever.search(question, top_k=top_k)
            except Exception as e:
                return {
                    "answer": f"❌ Retrieval error: {e}",
                    "sources": [],
                    "context_chunks": [],
                    "mode": mode,
                }

        if mode != "llm_only" and not chunks:
            return {
                "answer": "No relevant fragments found in the knowledge base for your query.",
                "sources": [],
                "context_chunks": [],
                "mode": mode,
            }

        # --- 2. Generation ---
        try:
            if mode == "strict_rag":
                if hasattr(self.generator, "generate_strict"):
                    answer = self.generator.generate_strict(question, chunks)
                else:
                    print("[WARN] generate_strict not found in Generator, falling back to generate_llm_first")
                    answer = self.generator.generate_llm_first(question, chunks)
            else:  # llm_first or llm_only
                answer = self.generator.generate_llm_first(question, chunks)
        except Exception as e:
            answer = f"❌ Generation error: {e}"

        # --- 3. Sources (deduplicated) ---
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
            "mode": mode,
            "prompt": getattr(
                self.generator,
                "last_prompt",
                None,
            ),
        }

if __name__ == "__main__":
    pipeline = RAGPipeline()

    print("\n" + "=" * 60)
    print("RAG system for building codes — LLM-first + RAG-verify")
    print("=" * 60)
    print("Modes:")
    print("  llm_first  (default) — LLM + RAG-verify")
    print("  strict_rag           — PDF context only")
    print("  llm_only             — LLM only, no RAG")
    print("\nCommands:")
    print("  /mode <name>         — switch mode")
    print("  exit / quit / q      — quit")
    print("=" * 60 + "\n")

    current_mode = "llm_first"

    while True:
        try:
            question = input(f"❓ [{current_mode}] Your question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[INFO] Shutting down")
            break

        if question.lower() in ("exit", "quit", "q"):
            break
        if not question:
            continue

        # Switch mode command
        if question.startswith("/mode "):
            new_mode = question[6:].strip()
            if new_mode in ("llm_first", "strict_rag", "llm_only"):
                current_mode = new_mode
                print(f"✅ Mode switched to: {current_mode}")
            else:
                print(f"❌ Unknown mode: {new_mode}. Allowed: llm_first, strict_rag, llm_only")
            continue

        print("\n⏳ Searching and generating the answer...")
        result = pipeline.query(question, mode=current_mode)

        print("\n" + "-" * 60)
        print(f"📝 ANSWER (mode={result.get('mode', 'N/A')}):")
        print(result["answer"])
        print("\n" + "-" * 60)
        if result["sources"]:
            print("📚 SOURCES:")
            for s in result["sources"]:
                print(f"  • [{s['domain']}] {s['document']} — section {s['section']} (version: {s['version']})")
        print("-" * 60 + "\n")
