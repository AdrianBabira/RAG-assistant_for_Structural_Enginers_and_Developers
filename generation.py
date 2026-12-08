"""
Answer generation module via Strata (OpenAI-compatible API).
"""
from typing import List, Dict

from openai import OpenAI

import config

import json


class Generator:
    def __init__(self):
        self.client = OpenAI(
            base_url=config.STRATA_BASE_URL,
            api_key=config.STRATA_API_KEY,
        )
        self.last_prompt = ""

    def generate_llm_first(self, query: str, context_chunks: List[Dict]) -> str:
        """LLM-first + RAG-verify: LLM отвечает из знаний, RAG проверяет."""
        # 1. Собираем контекст
        context_parts = []
        for i, chunk in enumerate(context_chunks, 1):
            src = f"[Источник {i}: {chunk['doc_name']}"
            if chunk.get("section_number"):
                src += f", раздел {chunk['section_number']}"
            src += "]"
            context_parts.append(f"{src}\n{chunk['text']}")
        context_text = "\n\n---\n\n".join(context_parts)[:config.MAX_CONTEXT_CHARS]

        system_prompt = """You are a highly qualified structural engineer with deep knowledge of Eurocodes (EN 1990, 1991, 1992, 1993, 1998, 1999) and ACI 318.

        Your task: provide a COMPLETE and ACCURATE answer, then verify it against the provided PDF fragments.

        ANSWER FORMAT (strict):

        ## Answer (from LLM knowledge)

        Give a full answer: definitions, formulas, tables, applications, clause numbers. Use your knowledge of EN 1992/1990/1991. If you know a formula — include it. If you know values from tables — include them.

        ## Verification against PDF

        For each key claim:
        - ✅ **Confirmed**: [quote from PDF] → Source N
        - ⚠️ **OCR error in PDF**: found 'XXX', expected 'YYY' → Source N
        - ℹ️ **Not found in PDF**: LLM knowledge only

        IMPORTANT:
        1. If a symbol in PDF has an OCR error (e.g., 'fek' instead of 'fck', 'fern' instead of 'fcm') — explicitly flag it as ⚠️ OCR error, but use the correct symbol in the answer.
        2. If PDF contradicts your answer — show both and note that it may be an OCR error or a different edition of the code.
        3. If context is empty — state "PDF context is absent, answer is from LLM knowledge only".
        4. Answer in the user's language.
        5. Do not invent clause numbers; if unsure, write "approximately §X.Y" or omit the number."""

        user_prompt = f"""ВОПРОС: {query}

PDF-КОНТЕКСТ:
{context_text if context_text else "(пусто — отвечай только из знаний)"}

Дай ответ в формате, описанном в системном промпте."""

        self.last_prompt = [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ]
        try:
            response = self.client.chat.completions.create(
                model=config.STRATA_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=config.LLM_TEMPERATURE,
                # max_tokens=config.LLM_MAX_TOKENS,
                timeout=180,
                extra_body={"reasoning_effort": "none"},
            )
            content = response.choices[0].message.content
            return content.strip() if content else "Модель вернула пустой ответ."
        except Exception as e:
            return f"❌ Ошибка при обращении к Strata: {e}"

    def generate(self, query: str, context_chunks: List[Dict]) -> str:
        """Старый strict-RAG (оставлен для обратной совместимости)."""
        return self.generate_llm_first(query, context_chunks)

    def generate_strict(self, query: str, context_chunks: List[Dict]) -> str:
        """Strict RAG: PDF context only, no baseline."""
        context_parts = []
        for i, chunk in enumerate(context_chunks, 1):
            src = f"[Source {i}: {chunk['doc_name']}"
            if chunk.get("section_number"):
                src += f", section {chunk['section_number']}"
            src += "]"
            context_parts.append(f"{src}\n{chunk['text']}")
        context_text = "\n\n---\n\n".join(context_parts)[:config.MAX_CONTEXT_CHARS]

        system_prompt = """You are a structural engineer. Answer ONLY based on the context below.
If the context does not contain the answer, say (in the user's language): "No answer in the provided fragments."
For each claim, cite the source (document + section)."""

        user_prompt = f"""CONTEXT:
{context_text}

QUESTION: {query}

ANSWER:"""

        self.last_prompt = [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ]
        try:
            response = self.client.chat.completions.create(
                model=config.STRATA_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=config.LLM_TEMPERATURE,
                # max_tokens=config.LLM_MAX_TOKENS,
                timeout=180,
                extra_body={"reasoning_effort": "none"},
            )
            content = response.choices[0].message.content
            return content.strip() if content else "Модель вернула пустой ответ."
        except Exception as e:
            return f"❌ Ошибка: {e}"