"""
Диагностика качества чанков после индексации.

Запуск:  python inspect_chunks.py
Вывод:   inspection_report.txt (читаемый) + консоль

Показывает:
  1. Общую статистику (children/parents, домены, языки)
  2. Подозрительные метаданные (language, doc_version, section_number)
  3. 5 случайных child-чанков
  4. 3 самых коротких (< 60 символов)
  5. 2 самых длинных (гигантские таблицы)
  6. Чанки с table_id (проверить, распарсились ли таблицы)
  7. Чанки с formula_id (проверить формулы)
  8. Чанки без section_number (плохо для цитирования)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import env_setup  # noqa: F401

import json
import random
import sys
from collections import Counter
from pathlib import Path

import config

random.seed(42)


def load_chunks() -> list:
    chunks = []
    with open(config.CHUNKS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))
    return chunks


def show(chunk: dict, label: str = "", max_text: int = 600) -> str:
    """Форматирует один чанк в читаемый текст."""
    lines = ["─" * 78]
    if label:
        lines.append(f"🏷️  {label}")
    lines.append(f"ID:        {chunk['id']}")
    lines.append(
        f"Doc:       {chunk.get('doc_name', '?')}"
    )
    lines.append(
        f"Domain:    {chunk.get('domain', '?'):<14} "
        f"Lang:   {chunk.get('language', '?'):<4} "
        f"Version: {chunk.get('doc_version', '?')}"
    )
    lines.append(
        f"Section:   {chunk.get('section_number', 'N/A') or 'N/A'}"
    )
    lines.append(
        f"Chapter:   {chunk.get('chapter')} | Sub: {chunk.get('subchapter')}"
    )
    lines.append(
        f"Table:     {chunk.get('table_id')} | Formula: {chunk.get('formula_id')} "
        f"| is_parent: {chunk.get('is_parent')}"
    )
    text = chunk["text"]
    lines.append(f"Length:    {len(text)} chars")
    preview = text[:max_text]
    if len(text) > max_text:
        preview += f"\n... [{len(text) - max_text} chars truncated]"
    lines.append("Text:")
    lines.append(preview)
    return "\n".join(lines)


def print_stats(chunks: list) -> str:
    """Агрегированная статистика."""
    children = [c for c in chunks if not c["is_parent"]]
    parents = [c for c in chunks if c["is_parent"]]
    lines = ["=" * 78, "1. ОБЩАЯ СТАТИСТИКА", "=" * 78]
    lines.append(f"Всего чанков:    {len(chunks)}")
    lines.append(f"  children:      {len(children)}")
    lines.append(f"  parents:       {len(parents)}")
    if children:
        lens = sorted(len(c["text"]) for c in children)
        n = len(lens)
        lines.append("")
        lines.append("Длины child-чанков (символов):")
        lines.append(f"  min:    {lens[0]}")
        lines.append(f"  p25:    {lens[n // 4]}")
        lines.append(f"  median: {lens[n // 2]}")
        lines.append(f"  p75:    {lens[3 * n // 4]}")
        lines.append(f"  p95:    {lens[int(n * 0.95)]}")
        lines.append(f"  max:    {lens[-1]}")
        lines.append(f"  avg:    {sum(lens) // n}")
        lines.append("")
        lines.append("Проблемные размеры:")
        lines.append(f"  < 60 chars:    {sum(1 for l in lens if l < 60)}")
        lines.append(f"  > 5000 chars:  {sum(1 for l in lens if l > 5000)}")
        lines.append(f"  > 10000 chars: {sum(1 for l in lens if l > 10000)}")
        lines.append(f"  > 30000 chars: {sum(1 for l in lens if l > 30000)}")

    lines.append("")
    lines.append("Распределение по домену / языку:")
    for (dom, lang), cnt in sorted(
        Counter((c.get("domain"), c.get("language")) for c in chunks).items()
    ):
        lines.append(f"  {dom:<15} {lang:<5} → {cnt}")

    lines.append("")
    lines.append("Метаданные — покрытие (только children):")
    total = len(children) or 1
    has_section = sum(1 for c in children if c.get("section_number"))
    has_chapter = sum(1 for c in children if c.get("chapter"))
    has_sub = sum(1 for c in children if c.get("subchapter"))
    has_table = sum(1 for c in children if c.get("table_id"))
    has_formula = sum(1 for c in children if c.get("formula_id"))
    lines.append(f"  section_number:  {has_section:>6} / {total}  ({has_section * 100 // total}%)")
    lines.append(f"  chapter:         {has_chapter:>6} / {total}  ({has_chapter * 100 // total}%)")
    lines.append(f"  subchapter:      {has_sub:>6} / {total}  ({has_sub * 100 // total}%)")
    lines.append(f"  table_id:        {has_table:>6} / {total}  ({has_table * 100 // total}%)")
    lines.append(f"  formula_id:      {has_formula:>6} / {total}  ({has_formula * 100 // total}%)")

    # Подозрительные языковые метки
    lines.append("")
    lines.append("Подозрительные метки language (имя содержит 'rus'/'ru', но language='en'):")
    suspicious_lang = [
        c for c in children
        if ("rus" in c.get("doc_name", "").lower() or "(ru" in c.get("doc_name", "").lower())
        and c.get("language") == "en"
    ]
    if suspicious_lang:
        seen = set()
        for c in suspicious_lang:
            key = c["doc_name"]
            if key not in seen:
                seen.add(key)
                lines.append(f"  ⚠️  {key}")
        lines.append(f"  Всего чанков с такой проблемой: {len(suspicious_lang)}")
    else:
        lines.append("  ✅ нет")

    lines.append("")
    lines.append("Файлы с doc_version='unknown':")
    unknown_ver = sorted({
        c["doc_name"] for c in children if c.get("doc_version") == "unknown"
    })
    if unknown_ver:
        for name in unknown_ver:
            lines.append(f"  ⚠️  {name}")
    else:
        lines.append("  ✅ нет")

    return "\n".join(lines)


def main():
    chunks = load_chunks()
    children = [c for c in chunks if not c["is_parent"]]
    parents = [c for c in chunks if c["is_parent"]]

    out = []

    # 1. Статистика
    out.append(print_stats(chunks))

    # 2. Случайные children
    out.append("")
    out.append("=" * 78)
    out.append("2. ПЯТЬ СЛУЧАЙНЫХ CHILD-ЧАНКОВ")
    out.append("=" * 78)
    for c in random.sample(children, min(5, len(children))):
        out.append(show(c))

    # 3. Самые короткие
    out.append("")
    out.append("=" * 78)
    out.append("3. ТРИ САМЫХ КОРОТКИХ CHILD-ЧАНКА (< 60 символов)")
    out.append("=" * 78)
    shortest = sorted(children, key=lambda c: len(c["text"]))[:3]
    for c in shortest:
        out.append(show(c))

    # 4. Самые длинные (гигантские таблицы)
    out.append("")
    out.append("=" * 78)
    out.append("4. ДВА САМЫХ ДЛИННЫХ CHILD-ЧАНКА (проверить таблицы)")
    out.append("=" * 78)
    longest = sorted(children, key=lambda c: len(c["text"]), reverse=True)[:2]
    for c in longest:
        out.append(show(c, max_text=800))

    # 5. С table_id
    out.append("")
    out.append("=" * 78)
    out.append("5. ДВА CHILD С table_id (проверить распознавание таблиц)")
    out.append("=" * 78)
    with_table = [c for c in children if c.get("table_id")]
    if with_table:
        for c in random.sample(with_table, min(2, len(with_table))):
            out.append(show(c))
    else:
        out.append("❌ Нет чанков с table_id — регексп не поймал ни одной таблицы")

    # 6. С formula_id
    out.append("")
    out.append("=" * 78)
    out.append("6. ОДИН CHILD С formula_id")
    out.append("=" * 78)
    with_formula = [c for c in children if c.get("formula_id")]
    if with_formula:
        out.append(show(random.choice(with_formula)))
    else:
        out.append("❌ Нет чанков с formula_id — регексп не поймал ни одной формулы")

    # 7. Без section_number
    out.append("")
    out.append("=" * 78)
    out.append("7. ДВА CHILD БЕЗ section_number (плохо для цитирования)")
    out.append("=" * 78)
    without_section = [c for c in children if not c.get("section_number")]
    if without_section:
        for c in random.sample(without_section, min(2, len(without_section))):
            out.append(show(c))
    else:
        out.append("✅ У всех чанков есть section_number")

    # 8. Parent-чанк для контраста
    out.append("")
    out.append("=" * 78)
    out.append("8. ОДИН СЛУЧАЙНЫЙ PARENT-ЧАНК (контекст для LLM)")
    out.append("=" * 78)
    if parents:
        out.append(show(random.choice(parents), max_text=800))

    # --- Вывод ---
    report = "\n".join(out)
    print(report)

    report_path = Path("inspection_report.txt")
    report_path.write_text(report, encoding="utf-8")
    print(f"\n💾 Отчёт сохранён в {report_path.absolute()}", file=sys.stderr)


if __name__ == "__main__":
    main()