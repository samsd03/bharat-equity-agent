import argparse
import json
from pathlib import Path

import chromadb
from chromadb.errors import NotFoundError
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHUNKS_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "data" / "chroma"
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_chunks(chunks_dir: Path) -> tuple[list[str], list[dict], list[str]]:
    documents = []
    metadatas = []
    ids = []

    for chunk_file in sorted(chunks_dir.glob("*/*_chunks.json")):
        with chunk_file.open("r", encoding="utf-8") as input_file:
            report = json.load(input_file)

        for chunk in report["chunks"]:
            documents.append(chunk["text"])
            metadatas.append(
                {
                    "company": chunk["company"],
                    "year": chunk["year"],
                    "source_file": chunk["source_file"],
                    "page_number": chunk["page_number"],
                }
            )
            ids.append(chunk["chunk_id"])

    return documents, metadatas, ids


def build_index(
    chunks_dir: Path,
    chroma_dir: Path,
    model_name: str,
    batch_size: int,
) -> int:
    documents, metadatas, ids = load_chunks(chunks_dir)
    if not documents:
        raise SystemExit(f"No chunk JSON files found under {chunks_dir}")

    model = SentenceTransformer(model_name)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    try:
        client.get_collection("filing_chunks")
        client.delete_collection("filing_chunks")
    except NotFoundError:
        pass
    collection = client.create_collection(
        name="filing_chunks",
        metadata={"embedding_model": model_name},
    )

    for start in range(0, len(documents), batch_size):
        end = min(start + batch_size, len(documents))
        embeddings = model.encode(
            documents[start:end],
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        collection.add(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
            embeddings=embeddings.tolist(),
        )
        print(f"Indexed {end}/{len(documents)} chunks")

    return len(documents)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a persistent Chroma filing index.")
    parser.add_argument("--chunks-dir", type=Path, default=DEFAULT_CHUNKS_DIR)
    parser.add_argument("--chroma-dir", type=Path, default=DEFAULT_CHROMA_DIR)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    count = build_index(
        args.chunks_dir,
        args.chroma_dir,
        args.model,
        args.batch_size,
    )
    print(f"Built Chroma index with {count} chunks at {args.chroma_dir}")


if __name__ == "__main__":
    main()
