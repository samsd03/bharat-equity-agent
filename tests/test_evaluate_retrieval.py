from src.evaluation.evaluate_retrieval import reciprocal_rank


def test_reciprocal_rank_returns_expected_rank():
    results = [
        {"company": "infosys", "page_number": 10},
        {"company": "infosys", "page_number": 16},
    ]

    assert reciprocal_rank(results, "infosys", 16) == 0.5


def test_reciprocal_rank_returns_zero_for_missing_result():
    results = [{"company": "tcs", "page_number": 58}]

    assert reciprocal_rank(results, "infosys", 16) == 0.0
