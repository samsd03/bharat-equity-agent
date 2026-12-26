import argparse
import json
from pathlib import Path

import fitz


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def extract_pdf(pdf_path: Path, processed_dir: Path) -> dict:
    company = pdf_path.parent.name
    report_year = "2025-2026"

    document = fitz.open(pdf_path)
    pages = []

    for page_number, page in enumerate(document, start=1):
        text = page.get_text("text").strip()
        pages.append(
            {
                "company": company,
                "year": report_year,
                "source_file": pdf_path.name,
                "page_number": page_number,
                "text": text,
            }
        )

    document.close()

    company_dir = processed_dir / company
    company_dir.mkdir(parents=True, exist_ok=True)
    output_path = company_dir / f"{pdf_path.stem}.json"

    record = {
        "company": company,
        "year": report_year,
        "source_file": pdf_path.name,
        "source_path": str(pdf_path),
        "page_count": len(pages),
        "pages": pages,
    }

    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(record, output_file, ensure_ascii=False, indent=2)

    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract annual-report PDFs into JSON.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    args = parser.parse_args()

    pdf_paths = sorted(args.raw_dir.glob("*/*.pdf"))
    if not pdf_paths:
        raise SystemExit(f"No PDFs found under {args.raw_dir}")

    for pdf_path in pdf_paths:
        record = extract_pdf(pdf_path, args.processed_dir)
        non_empty_pages = sum(bool(page["text"]) for page in record["pages"])
        print(
            f"{record['company']}: {record['page_count']} pages "
            f"({non_empty_pages} with text) -> "
            f"{args.processed_dir / record['company'] / (pdf_path.stem + '.json')}"
        )


if __name__ == "__main__":
    main()
