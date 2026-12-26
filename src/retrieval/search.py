import argparse
from functools import lru_cache
import re
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "data" / "chroma"
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "for", "from",
    "fy", "hdfc", "how", "icici", "in", "infosys", "is", "it", "of", "on",
    "reliance", "tcs", "the", "to", "was", "what", "were", "with", "bank",
}


def lexical_score(query: str, document: str) -> tuple[float, bool]:
    query_sequence = [
        token
        for token in re.findall(r"[a-z0-9]+", query.lower())
        if token not in STOP_WORDS
    ]
    query_tokens = set(query_sequence)
    if not query_tokens:
        return 0.0, False
    document_tokens = set(re.findall(r"[a-z0-9]+", document.lower()))
    token_score = len(query_tokens & document_tokens) / len(query_tokens)
    phrase_match = any(
        f"{left} {right}" in document.lower()
        for left, right in zip(query_sequence, query_sequence[1:])
        if not left.isdigit() and not right.isdigit()
    )
    return token_score, phrase_match


@lru_cache(maxsize=2)
def load_model(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def search_chunks(
    query: str,
    chroma_dir: Path = DEFAULT_CHROMA_DIR,
    model_name: str = DEFAULT_MODEL,
    company: str | None = None,
    limit: int = 5,
) -> list[dict]:
    model = load_model(model_name)
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
    ).tolist()

    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_collection("filing_chunks")

    where = {"company": company} if company else None
    semantic = collection.query(
        query_embeddings=query_embedding,
        n_results=min(max(limit * 10, 50), collection.count()),
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    semantic_scores = {}
    for document, metadata, distance in zip(
        semantic["documents"][0],
        semantic["metadatas"][0],
        semantic["distances"][0],
    ):
        key = (metadata["company"], metadata["source_file"], metadata["page_number"], document)
        semantic_scores[key] = (distance, max(0.0, 1.0 - distance / 2.0))

    lexical = collection.get(
        where=where,
        include=["documents", "metadatas"],
    )
    matches = []
    for document, metadata in zip(lexical["documents"], lexical["metadatas"]):
        key = (metadata["company"], metadata["source_file"], metadata["page_number"], document)
        distance, vector_score = semantic_scores.get(key, (None, 0.0))
        term_score, phrase_match = lexical_score(query, document)
        score = (
            0.35 * term_score
            + 0.25 * vector_score
            + (0.40 if phrase_match else 0.0)
        )
        if term_score == 0.0 and vector_score == 0.0:
            continue
        matches.append(
            {
                "text": document,
                "company": metadata["company"],
                "year": metadata["year"],
                "source_file": metadata["source_file"],
                "page_number": metadata["page_number"],
                "distance": distance,
                "_score": score,
            }
        )

    matches.sort(key=lambda match: match["_score"], reverse=True)
    for match in matches:
        match.pop("_score")
    return matches[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the annual-report vector index.")
    parser.add_argument("query")
    parser.add_argument("--company")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()

    for match in search_chunks(
        args.query,
        company=args.company,
        limit=args.limit,
    ):
        distance = match["distance"]
        distance_text = f"{distance:.4f}" if distance is not None else "n/a"
        print(f"{match['company']} page {match['page_number']} (distance {distance_text})")
        print(match["text"][:500])
        print()


if __name__ == "__main__":
    main()
