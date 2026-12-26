from src.retrieval.prompts import build_rag_messages


def test_rag_prompt_requires_exact_metric_units_and_reporting_basis():
    messages = build_rag_messages("What was the capital ratio?", "Excerpt text")

    system_prompt = messages[0]["content"]
    assert "Preserve the reported units" in system_prompt
    assert "distinguish standalone from consolidated figures" in system_prompt
    assert "do not abstain or claim it is missing" in system_prompt
    assert messages[1]["content"] == "Question:\nWhat was the capital ratio?\n\nAnnual-report excerpts:\nExcerpt text"
