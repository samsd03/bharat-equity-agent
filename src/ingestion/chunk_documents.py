import argparse
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = end - overlap

    return chunks


def chunk_report(input_path: Path, processed_dir: Path, chunk_size: int, overlap: int) -> dict:
    with input_path.open("r", encoding="utf-8") as input_file:
        report = json.load(input_file)

    chunks = []
    chunk_index = 0

    for page in report["pages"]:
        page_text = page["text"].strip()
        if not page_text:
            continue

        for chunk_text in split_text(page_text, chunk_size, overlap):
            chunks.append(
                {
                    "chunk_id": f"{report['company']}-{chunk_index}",
                    "company": report["company"],
                    "year": report["year"],
                    "source_file": report["source_file"],
                    "page_number": page["page_number"],
                    "text": chunk_text,
                }
            )
            chunk_index += 1

    company_dir = processed_dir / report["company"]
    company_dir.mkdir(parents=True, exist_ok=True)
    output_path = company_dir / f"{input_path.stem}_chunks.json"

    result = {
        "company": report["company"],
        "year": report["year"],
        "source_file": report["source_file"],
        "chunk_count": len(chunks),
        "chunks": chunks,
    }

    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(result, output_file, ensure_ascii=False, indent=2)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Split extracted annual-report pages into chunks.")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--chunk-size", type=int, default=1200)
    parser.add_argument("--overlap", type=int, default=200)
    args = parser.parse_args()

    report_paths = sorted(
        path
        for path in args.processed_dir.glob("*/*.json")
        if not path.stem.endswith("_chunks")
    )
    if not report_paths:
        raise SystemExit(f"No extracted report JSON files found under {args.processed_dir}")

    for report_path in report_paths:
        result = chunk_report(
            report_path,
            args.processed_dir,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
        )
        print(
            f"{result['company']}: {result['chunk_count']} chunks "
            f"-> {args.processed_dir / result['company'] / (report_path.stem + '_chunks.json')}"
        )


if __name__ == "__main__":
    main()
