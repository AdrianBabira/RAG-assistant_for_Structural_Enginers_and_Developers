"""
Проверка: есть ли в PDF текстовый слой (можно ли do_ocr=False).
Запуск: python check_pdf_text.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import env_setup  # noqa: F401

from pathlib import Path
import pypdf

import config

# Пороги
MIN_CHARS_ON_PAGE = 200      # меньше — подозрительно
SCAN_THRESHOLD = 100         # меньше — почти наверняка скан


def check_pdf(pdf_path: Path):
    try:
        reader = pypdf.PdfReader(str(pdf_path))
        n_pages = len(reader.pages)

        # Сэмплируем страницы (не все — быстро)
        sample_idx = [n_pages // 4, n_pages // 2, 3 * n_pages // 4] if n_pages > 4 else list(range(n_pages))
        sample_idx = [i for i in sample_idx if i < n_pages]

        chars_per_page = []
        for i in sample_idx:
            try:
                text = reader.pages[i].extract_text() or ""
                chars_per_page.append(len(text))
            except Exception:
                chars_per_page.append(0)

        avg_chars = sum(chars_per_page) / max(len(chars_per_page), 1)
        min_chars = min(chars_per_page) if chars_per_page else 0

        if avg_chars >= MIN_CHARS_ON_PAGE:
            verdict = "✅ TEXT"
        elif avg_chars >= SCAN_THRESHOLD:
            verdict = "⚠️  MIXED (check manually)"
        else:
            verdict = "❌ SCAN (needs OCR)"

        return {
            "path": str(pdf_path.relative_to(config.DATA_DIR)),
            "pages": n_pages,
            "avg_chars": int(avg_chars),
            "min_chars": min_chars,
            "verdict": verdict,
        }
    except Exception as e:
        return {
            "path": str(pdf_path.relative_to(config.DATA_DIR)),
            "pages": -1,
            "avg_chars": -1,
            "min_chars": -1,
            "verdict": f"💥 ERROR: {e}",
        }


def main():
    pdf_files = list(config.DATA_DIR.rglob("*.pdf"))
    if not pdf_files:
        print(f"❌ No PDFs in {config.DATA_DIR}")
        return

    print(f"🔍 Checking {len(pdf_files)} PDFs...\n")

    results = []
    for i, pdf in enumerate(sorted(pdf_files), 1):
        print(f"[{i}/{len(pdf_files)}] {pdf.name}", end=" ", flush=True)
        r = check_pdf(pdf)
        results.append(r)
        print(f"→ {r['verdict']}  ({r['pages']} pp, avg {r['avg_chars']} chars)")

    # Сводка
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    ok = [r for r in results if r["verdict"].startswith("✅")]
    mixed = [r for r in results if r["verdict"].startswith("⚠")]
    scans = [r for r in results if r["verdict"].startswith("❌")]
    errors = [r for r in results if r["verdict"].startswith("💥")]

    print(f"\n✅ TEXT (safe for do_ocr=False):     {len(ok)}")
    print(f"⚠️  MIXED (manual check):            {len(mixed)}")
    print(f"❌ SCAN (will be lost without OCR): {len(scans)}")
    print(f"💥 ERROR:                            {len(errors)}")

    if scans:
        print("\n❌ FILES THAT WILL BE LOST WITH do_ocr=False:")
        for r in scans:
            print(f"   - {r['path']}  (avg {r['avg_chars']} chars/page)")

    if mixed:
        print("\n⚠️  MIXED — open and check manually:")
        for r in mixed:
            print(f"   - {r['path']}  (avg {r['avg_chars']}, min {r['min_chars']})")

    if errors:
        print("\n💥 ERRORS — cannot read:")
        for r in errors:
            print(f"   - {r['path']}: {r['verdict']}")

    # Файл с деталями
    with open("pdf_check_report.txt", "w", encoding="utf-8") as f:
        f.write(f"{'VERDICT':<25} {'PAGES':>6} {'AVG':>6} {'MIN':>6}  PATH\n")
        f.write("-" * 100 + "\n")
        for r in results:
            f.write(f"{r['verdict']:<25} {r['pages']:>6} {r['avg_chars']:>6} {r['min_chars']:>6}  {r['path']}\n")
    print(f"\n💾 Подробный отчёт: pdf_check_report.txt")


if __name__ == "__main__":
    main()