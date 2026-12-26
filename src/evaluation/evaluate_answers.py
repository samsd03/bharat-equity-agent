import argparse
import json
import sys
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llm.client import call_llm
from src.retrieval.prompts import build_rag_messages
from src.retrieval.search import search_chunks


DEFAULT_QUESTIONS = PROJECT_ROOT / "data" / "evaluation" / "retrieval_questions.json"
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "data" / "chroma"
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def format_context(matches: list[dict]) -> str:
    return "\n\n".join(
        f"[Source: {match['company']} - {match['source_file']} - "
        f"page {match['page_number']}]\n{match['text']}"
        for match in matches
    )


def select_questions(questions: list[dict], per_company: int) -> list[dict]:
    selected = []
    counts = {}
    for question in questions:
        company = question["company"]
        if counts.get(company, 0) < per_company:
            selected.append(question)
            counts[company] = counts.get(company, 0) + 1
    return selected


def parse_judgment(value: bool | str, field: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized == "true":
            return True
        if normalized == "false":
            return False
    raise ValueError(f"Judge field {field!r} must be a boolean")


def evaluate_answer(
    question: str,
    expected_answer: str,
    generated_answer: str,
    context: str,
    judge_tier: str = "fast",
) -> dict:
    judge_prompt = [
        {
            "role": "system",
            "content": (
                "Evaluate the generated answer against both the evidence and reference answer. "
                "Faithfulness means claims are supported by the evidence. Relevance means it addresses "
                "the question. Correctness means it gives the materially correct reference answer; "
                "an abstention is incorrect when the reference provides an answer. "
                "Return JSON only with keys faithfulness, relevance, correctness, and reason. "
                "All three scores must be true or false."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question: {question}\n"
                f"Reference answer: {expected_answer}\n"
                f"Generated answer: {generated_answer}\n"
                f"Evidence: {context}\n"
                "Is the answer faithful to the evidence? Is it relevant to the question? "
                "Does it provide the materially correct reference answer?"
            ),
        },
    ]
    raw = call_llm(judge_prompt, tier=judge_tier)
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()
    judgment = json.loads(raw)
    for field in ("faithfulness", "relevance", "correctness"):
        judgment[field] = parse_judgment(judgment[field], field)
    reason = judgment.get("reason")
    if reason is not None and not isinstance(reason, str):
        raise ValueError("Judge field 'reason' must be text when provided")
    if reason is None:
        warnings.warn("LLM judge omitted optional 'reason' field", stacklevel=2)
    judgment["reason"] = reason
    return judgment


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG answer faithfulness and relevance.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--chroma-dir", type=Path, default=DEFAULT_CHROMA_DIR)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument(
        "--max-questions",
        type=int,
        help="Evaluate only the first N questions; --limit controls chunks retrieved per question",
    )
    parser.add_argument(
        "--per-company",
        type=int,
        help="Evaluate up to N questions for each company represented in the dataset",
    )
    parser.add_argument(
        "--company",
        action="append",
        help="Evaluate only this company; may be supplied multiple times",
    )
    parser.add_argument("--tier", default="fast")
    parser.add_argument("--judge-tier", default="fast")
    args = parser.parse_args()

    with args.questions.open("r", encoding="utf-8") as input_file:
        questions = json.load(input_file)
    if args.company:
        selected_companies = set(args.company)
        questions = [
            item for item in questions if item["company"] in selected_companies
        ]
    if args.max_questions is not None and args.per_company is not None:
        parser.error("--max-questions and --per-company cannot be used together")
    if args.max_questions is not None:
        if args.max_questions <= 0:
            parser.error("--max-questions must be greater than zero")
        questions = questions[: args.max_questions]
    if args.per_company is not None:
        if args.per_company <= 0:
            parser.error("--per-company must be greater than zero")
        questions = select_questions(questions, args.per_company)
    if not questions:
        parser.error("No questions selected for evaluation")

    faithful = 0
    relevant = 0
    correct = 0
    results = []
    for item in questions:
        matches = search_chunks(
            item["question"],
            chroma_dir=args.chroma_dir,
            model_name=args.model,
            company=item["company"],
            limit=args.limit,
        )
        context = format_context(matches)
        if len(context) > 6000:
            context = context[:6000]
        answer = call_llm(
            build_rag_messages(item["question"], context),
            tier=args.tier,
        )
        judgment = evaluate_answer(
            item["question"],
            item["answer"],
            answer,
            context,
            judge_tier=args.judge_tier,
        )
        faithful += bool(judgment["faithfulness"])
        relevant += bool(judgment["relevance"])
        correct += bool(judgment["correctness"])
        results.append(
            {
                "question": item["question"],
                "answer": answer,
                "faithfulness": judgment["faithfulness"],
                "relevance": judgment["relevance"],
                "correctness": judgment["correctness"],
                "reason": judgment["reason"],
            }
        )

    print(
        json.dumps(
            {
                "questions": len(results),
                "faithfulness_rate": round(faithful / len(results), 4),
                "relevance_rate": round(relevant / len(results), 4),
                "correctness_rate": round(correct / len(results), 4),
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
