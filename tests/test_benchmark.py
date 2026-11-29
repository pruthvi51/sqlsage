from sqlsage.eval.benchmark import run_evaluation_benchmark


def test_benchmark_metrics():
    res = run_evaluation_benchmark()
    assert res["total_test_queries"] == 150
    assert res["gold_queries_verified"] == 150
    assert res["syntax_validity_pct"] == 100.0
    assert res["hallucination_rate_pct"] == 0.0
    assert res["context_token_reduction_pct"] > 50.0
    assert res["retrieval_recall_pct"] > 90.0
    assert res["self_correction_repair_rate_pct"] >= 50.0
    assert res["predicted_executable_pct"] >= 80.0
