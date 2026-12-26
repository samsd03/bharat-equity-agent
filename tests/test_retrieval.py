from src.retrieval.search import lexical_score
from src.retrieval import search as retrieval_search


def test_lexical_score_boosts_relevant_phrase_without_company_or_year_terms():
    query = "What was HDFC Bank net revenue for FY 2025-26?"

    evidence = "Net revenue (net interest income plus other income) for the year ended March 31, 2026."
    unrelated = "HDFC Bank Integrated Annual Report 2025-26 segment reporting for business revenue."

    assert lexical_score(query, evidence)[1] is True
    assert lexical_score(query, unrelated)[1] is False


def test_search_chunks_reranks_exact_phrase_and_preserves_citation_metadata(monkeypatch, tmp_path):
    exact = "Net revenue for FY 2025-26 was Rs 100 crore."
    semantic_match = "FY 2025-26 report discusses revenue across business segments."
    metadata = [
        {
            "company": "hdfc",
            "year": "2025-2026",
            "source_file": "annual-report.pdf",
            "page_number": 16,
        },
        {
            "company": "hdfc",
            "year": "2025-2026",
            "source_file": "annual-report.pdf",
            "page_number": 44,
        },
    ]

    class FakeModel:
        def encode(self, queries, normalize_embeddings):
            assert normalize_embeddings is True
            class Embedding:
                def tolist(self):
                    return [[0.1, 0.2]]

            return Embedding()

    class FakeCollection:
        def count(self):
            return 2

        def query(self, **kwargs):
            assert kwargs["where"] == {"company": "hdfc"}
            return {
                "documents": [[exact, semantic_match]],
                "metadatas": [[metadata[0], metadata[1]]],
                "distances": [[0.4, 0.3]],
            }

        def get(self, **kwargs):
            assert kwargs["where"] == {"company": "hdfc"}
            return {
                "documents": [exact, semantic_match],
                "metadatas": metadata,
            }

    class FakeClient:
        def get_collection(self, name):
            assert name == "filing_chunks"
            return FakeCollection()

    monkeypatch.setattr(retrieval_search, "load_model", lambda model_name: FakeModel())
    monkeypatch.setattr(
        retrieval_search.chromadb,
        "PersistentClient",
        lambda path: FakeClient(),
    )

    results = retrieval_search.search_chunks(
        "What was net revenue for FY 2025-26?",
        chroma_dir=tmp_path,
        company="hdfc",
        limit=2,
    )

    assert results[0]["text"] == exact
    assert results[0]["source_file"] == "annual-report.pdf"
    assert results[0]["page_number"] == 16
