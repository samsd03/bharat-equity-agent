import json

import pytest

from src.evaluation import evaluate_answers


def test_format_context_includes_source_and_page():
    context = evaluate_answers.format_context(
        [
            {
                "company": "hdfc",
                "source_file": "annual-report.pdf",
                "page_number": 16,
                "text": "Net revenue was Rs 1,91,218.6 crore.",
            }
        ]
    )

    assert "[Source: hdfc - annual-report.pdf - page 16]" in context
    assert "Net revenue was Rs 1,91,218.6 crore." in context


def test_select_questions_takes_requested_count_per_company():
    questions = [
        {"company": "hdfc", "question": "HDFC 1"},
        {"company": "hdfc", "question": "HDFC 2"},
        {"company": "tcs", "question": "TCS 1"},
        {"company": "tcs", "question": "TCS 2"},
    ]

    selected = evaluate_answers.select_questions(questions, per_company=1)

    assert [item["question"] for item in selected] == ["HDFC 1", "TCS 1"]


def test_answer_judge_returns_correctness_score(monkeypatch):
    response = {
        "faithfulness": True,
        "relevance": True,
        "correctness": False,
        "reason": "The answer abstained despite a reference answer.",
    }

    def fake_call_llm(messages, tier):
        assert "correctness" in messages[0]["content"]
        assert "Reference answer: Rs 1,91,218.6 crore" in messages[1]["content"]
        return json.dumps(response)

    monkeypatch.setattr(evaluate_answers, "call_llm", fake_call_llm)
    judgment = evaluate_answers.evaluate_answer(
        "What was HDFC Bank's net revenue?",
        "Rs 1,91,218.6 crore",
        "Not found in evidence.",
        "Excerpt without revenue.",
    )

    assert judgment["correctness"] is False


def test_judgment_parser_handles_string_false_as_false():
    assert evaluate_answers.parse_judgment("false", "correctness") is False


def test_judgment_parser_rejects_unexpected_values():
    try:
        evaluate_answers.parse_judgment("unknown", "correctness")
    except ValueError as exc:
        assert "must be a boolean" in str(exc)
    else:
        raise AssertionError("Expected ValueError")


def test_answer_judge_accepts_missing_optional_reason(monkeypatch):
    response = {
        "faithfulness": True,
        "relevance": True,
        "correctness": False,
    }

    monkeypatch.setattr(
        evaluate_answers,
        "call_llm",
        lambda messages, tier: json.dumps(response),
    )
    with pytest.warns(UserWarning, match="omitted optional 'reason' field"):
        judgment = evaluate_answers.evaluate_answer(
            "Question",
            "Reference",
            "Generated",
            "Evidence",
        )

    assert judgment["correctness"] is False
    assert judgment["reason"] is None
