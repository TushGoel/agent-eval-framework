"""Tests for metric summary computation."""

from src.metrics import EvalResult, compute_summary


def _results(latencies: list[float]) -> list[EvalResult]:
    return [
        EvalResult(case_id=f"c{i}", input={}, expected="x", actual="x", passed=True, latency_ms=ms)
        for i, ms in enumerate(latencies)
    ]


def test_p95_is_nearest_rank():
    # Nearest rank for n=10: ceil(0.95 * 10) = 10th value
    summary = compute_summary(_results([float(ms) for ms in range(10, 110, 10)]))
    assert summary.p95_latency_ms == 100.0


def test_summary_labels_average_as_mean():
    summary = compute_summary(_results([10.0, 20.0, 60.0]))
    assert "mean=30ms" in str(summary)
    assert "p50" not in str(summary)
