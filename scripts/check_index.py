"""Проверка структуры индекса после переиндексации."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import env_setup  # noqa: F401

import json
import sqlite3
from collections import Counter

import config


def main():
    # --- 1. Структура чанков ---
    print("=" * 60)
    print("1. СТРУКТУРА ЧАНКОВ")
    print("=" * 60)
    chunks = []
    with open(config.CHUNKS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))

    children = [c for c in chunks if not c["is_parent"]]
    parents = [c for c in chunks if c["is_parent"]]
    lens = sorted(len(c["text"]) for c in children)

    print(f"Всего:          {len(chunks)}")
    print(f"Children:       {len(children)}")
    print(f"Parents:        {len(parents)}")
    print(f"Ratio:          {len(children) / max(len(parents), 1):.2f}")
    print(f"Min child len:  {lens[0]}")
    print(f"Median:         {lens[len(lens) // 2]}")
    print(f"P95:            {lens[int(len(lens) * 0.95)]}")
    print(f"Max child len:  {lens[-1]}")
    print(f">2000 chars:    {sum(1 for l in lens if l > 2000)}")
    print(f">5000 chars:    {sum(1 for l in lens if l > 5000)}")
    print(f">10000 chars:   {sum(1 for l in lens if l > 10000)}")

    # --- 2. Метаданные ---
    print("\n" + "=" * 60)
    print("2. МЕТАДАННЫЕ")
    print("=" * 60)
    conn = sqlite3.connect(config.DB_PATH)
    cur = conn.cursor()

    # Языки
    rows = cur.execute(
        "SELECT language, COUNT(*) FROM chunks GROUP BY language ORDER BY language"
    ).fetchall()
    print("language:")
    for lang, cnt in rows:
        print(f"  {lang}: {cnt}")

    # Unknown version
    unknown = cur.execute(
        "SELECT COUNT(*) FROM chunks WHERE doc_version='unknown'"
    ).fetchone()[0]
    print(f"\nunknown doc_version: {unknown}")

    # ru with (rus)
    ru_rus = cur.execute(
        "SELECT COUNT(*) FROM chunks WHERE doc_name LIKE '%(rus)%' AND language='ru'"
    ).fetchone()[0]
    print(f"ru файлы с (rus) в имени: {ru_rus}")

    # Покрытие section_number
    total = cur.execute("SELECT COUNT(*) FROM chunks WHERE is_parent=0").fetchone()[0]
    has_section = cur.execute(
        "SELECT COUNT(*) FROM chunks WHERE is_parent=0 AND section_number != ''"
    ).fetchone()[0]
    print(f"section_number: {has_section}/{total} ({has_section * 100 // max(total, 1)}%)")

    # table_id / formula_id
    has_table = cur.execute(
        "SELECT COUNT(*) FROM chunks WHERE is_parent=0 AND table_id IS NOT NULL"
    ).fetchone()[0]
    has_formula = cur.execute(
        "SELECT COUNT(*) FROM chunks WHERE is_parent=0 AND formula_id IS NOT NULL"
    ).fetchone()[0]
    print(f"table_id:       {has_table}/{total} ({has_table * 100 // max(total, 1)}%)")
    print(f"formula_id:     {has_formula}/{total} ({has_formula * 100 // max(total, 1)}%)")

    # Топ-5 документов по числу чанков
    print("\nТоп-5 документов (по children):")
    rows = cur.execute(
        """SELECT doc_name, COUNT(*) FROM chunks
           WHERE is_parent=0 GROUP BY doc_name
           ORDER BY COUNT(*) DESC LIMIT 5"""
    ).fetchall()
    for name, cnt in rows:
        print(f"  {cnt:>5}  {name}")

    # --- 3. Проверка boilerplate ---
    print("\n" + "=" * 60)
    print("3. BOILERPLATE CHECK (должно быть 0)")
    print("=" * 60)
    boilerplate = cur.execute(
        """SELECT COUNT(*) FROM chunks
           WHERE text LIKE '%EDICT OF GOVERNMENT%'
              OR text LIKE '%In order to promote public education%'"""
    ).fetchone()[0]
    print(f"EDICT / public education:  {boilerplate}")

    greek_glossary = cur.execute(
        """SELECT COUNT(*) FROM chunks
           WHERE section_number LIKE '%Строчные буквы греческого%'
              OR section_number LIKE '%Greek lower case%'"""
    ).fetchone()[0]
    print(f"Greek glossary chunks:     {greek_glossary}")

    conn.close()

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)


if __name__ == "__main__":
    main()