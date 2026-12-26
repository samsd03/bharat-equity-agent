import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.search import search_chunks


DEFAULT_QUESTIONS = PROJECT_ROOT / "data" / "evaluation" / "retrieval_questions.json"
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "data" / "chroma"
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def reciprocal_rank(results: list[dict], company: str, page_number: int) -> float:
    for rank, result in enumerate(results, start=1):
        if result["company"] == company and result["page_number"] == page_number:
            return 1.0 / rank
    return 0.0


def evaluate(
    questions_path: Path,
    chroma_dir: Path,
    model_name: str,
    k: int,
    filter_company: bool = False,
) -> dict:
    with questions_path.open("r", encoding="utf-8") as input_file:
        questions = json.load(input_file)

    hits = 0
    reciprocal_ranks = []
    company_results = defaultdict(lambda: {"hits": 0, "total": 0, "rr": []})

    for item in questions:
        matches = search_chunks(
            item["question"],
            chroma_dir=chroma_dir,
            model_name=model_name,
            company=item["company"] if filter_company else None,
            limit=k,
        )

        rr = reciprocal_rank(matches, item["company"], item["page_number"])
        if rr:
            hits += 1

        reciprocal_ranks.append(rr)
        company_results[item["company"]]["total"] += 1
        company_results[item["company"]]["rr"].append(rr)
        if rr:
            company_results[item["company"]]["hits"] += 1

    per_company = {}
    for company, values in sorted(company_results.items()):
        per_company[company] = {
            "hit_rate": round(values["hits"] / values["total"], 4),
            "mrr": round(sum(values["rr"]) / values["total"], 4),
            "hits": values["hits"],
            "total": values["total"],
        }

    return {
        "questions": len(questions),
        "k": k,
        "company_filter": filter_company,
        "hit_rate": round(hits / len(questions), 4),
        "mrr": round(sum(reciprocal_ranks) / len(reciprocal_ranks), 4),
        "per_company": per_company,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate annual-report retrieval.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--chroma-dir", type=Path, default=DEFAULT_CHROMA_DIR)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--company-filter",
        action="store_true",
        help="Restrict each search to the question's company",
    )
    args = parser.parse_args()

    report = evaluate(
        args.questions,
        args.chroma_dir,
        args.model,
        args.k,
        args.company_filter,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
