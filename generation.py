"""
Answer generation module via Strata (OpenAI-compatible API).
"""
from typing import List, Dict

from openai import OpenAI

import config


class Generator:
    """Generates an answer using the LLM running in Strata."""

    def __init__(self):
        self.client = OpenAI(
            base_url=config.STRATA_BASE_URL,
            api_key=config.STRATA_API_KEY,
        )

    def generate(self, query: str, context_chunks: List[Dict]) -> str:
        """
        Builds the prompt and sends the request to the LLM.
        Returns the answer text.
        """
        # 1. Assemble context with source references
        context_parts = []
        for i, chunk in enumerate(context_chunks, 1):
            source_info = f"[Источник {i}: {chunk['doc_name']}"
            if chunk.get("section_number"):
                source_info += f", раздел {chunk['section_number']}"
            if chunk.get("doc_version") and chunk["doc_version"] != "unknown":
                source_info += f", версия {chunk['doc_version']}"
            source_info += "]"
            context_parts.append(f"{source_info}\n{chunk['text']}")

        context_text = "\n\n---\n\n".join(context_parts)
        context_text = context_text[:config.MAX_CONTEXT_CHARS]

        # 2. Build the strict prompt
        system_prompt = """Ты — высококвалифицированный инженер-конструктор. 
        Твоя задача — отвечать на вопросы, основываясь ИСКЛЮЧИТЕЛЬНО на предоставленных фрагментах нормативных документов.

        ПРАВИЛА:
        1. Используй ТОЛЬКО информацию из контекста ниже.
        2. Для каждого утверждения указывай источник: название документа и номер пункта/раздела.
        3. Если в контексте нет ответа, скажи: "В предоставленных фрагментах ответа нет." Не додумывай.
        4. Отвечай на языке пользователя.
        5. Будь точным и лаконичным. Приводи конкретные числа, классы, коэффициенты, если они есть в контексте.
        6. **Приоритет EN 1990 над НП**: если в контексте есть и европейский EN 1990, и Национальное приложение (НП, СП РК) — сначала приводи **базовые рекомендации EN 1990** (Таблицы A1.2 A/B/C), затем — уточнения из НП, если они явно относятся к вопросу.
        7. **Не путай обозначения**:
           - γ_G,sup / γ_G,inf — парциальные коэффициенты по нагрузке (базовые значения)
           - ξ — коэффициент СНИЖЕНИЯ (применяется к γ_G,sup в формуле 6.10b)
           - γ_Sd — коэффициент неопределённости модели (диапазон 1.05–1.15)
        8. **Не пересказывай формулы** (6.10), (6.10a), (6.10b) полностью — просто укажи, что «применяется формула (6.10) / (6.10a) / (6.10b) по выбору НП».
        9. **Приоритет таблиц**: если в контексте есть чанк, у которого `section_number` содержит «Таблица» / «Table» (например, «Таблица A1.2 C», «Table A1.2 B», «Таблица A1.1») — **используй значения из таблицы в первую очередь**, а не выводи их из примечаний к формулам. Таблицы содержат **прямые** рекомендуемые значения γ_G,sup, γ_G,inf, γ_Q, ψ.
        """

        user_prompt = f"""КОНТЕКСТ:
{context_text}

ВОПРОС: {query}

ОТВЕТ (с указанием источников):"""

        # 3. Send the request to Strata
        try:
            response = self.client.chat.completions.create(
                model=config.STRATA_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=config.LLM_TEMPERATURE,
                max_tokens=config.LLM_MAX_TOKENS,
                extra_body={
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=120
            )
            content = response.choices[0].message.content

            if content is None:
                return "Модель вернула пустой ответ."

            content = content.strip()

            if not content:
                return "Модель вернула пустой ответ."

            return content

        except Exception as e:
            return f"❌ Ошибка при обращении к Strata: {e}\n\nПроверьте, что Strata запущена и модель '{config.STRATA_MODEL}' доступна."