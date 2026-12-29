import pytest

from src.metrics import compute_metrics, is_slo_met


def test_compute_metrics():

    results = [
        {
            "status": "success",
            "ttft": 0.2,
            "tpot": 0.03,
            "latency": 2.1,
            "completion_tokens": 64
        },
        {
            "status": "success",
            "ttft": 0.4,
            "tpot": 0.04,
            "latency": 5.5,
            "completion_tokens": 128
        },
        {
            "status": "success",
            "ttft": 0.7,
            "tpot": 0.03,
            "latency": 2.6,
            "completion_tokens": 64
        },
        {
            "status": "failed"
        }
    ]

    metrics = compute_metrics(
        results,
        total_time=6.0,
        ttft_slo=0.5,
        tpot_slo=0.05
    )

    assert metrics["total_requests"] == 4
    assert metrics["successful_requests"] == 3
    assert metrics["failed_requests"] == 1
    assert metrics["slo_met_requests"] == 2
    assert metrics["success_rate"] == pytest.approx(0.75)
    assert metrics["slo_attainment"] == pytest.approx(0.5)
    assert metrics["request_throughput"] == pytest.approx(0.5)
    assert metrics["token_throughput"] == pytest.approx(256 / 6)
    assert metrics["goodput"] == pytest.approx(2 / 6)
    assert metrics["p50_ttft"] == pytest.approx(0.4)
    assert metrics["p95_ttft"] == pytest.approx(0.67)


def test_empty_results():
    metrics = compute_metrics([], total_time=6.0, ttft_slo=0.5, tpot_slo=0.05)

    assert metrics["total_requests"] == 0
    assert metrics["success_rate"] is None
    assert metrics["slo_attainment"] is None
    assert metrics["request_throughput"] == 0
    assert metrics["token_throughput"] == 0
    assert metrics["goodput"] == 0

    for metric in ("ttft", "tpot", "latency"):
        assert metrics[f"p50_{metric}"] is None
        assert metrics[f"p95_{metric}"] is None


def test_all_failed():
    results = [{"status": "failed"}, {"status": "failed"}]
    metrics = compute_metrics(results, total_time=6.0, ttft_slo=0.5, tpot_slo=0.05)

    assert metrics["failed_requests"] == 2
    assert metrics["successful_requests"] == 0
    assert metrics["slo_met_requests"] == 0
    assert metrics["success_rate"] == 0
    assert metrics["slo_attainment"] == 0
    assert metrics["goodput"] == 0


def test_single_token_slo():
    result = {
        "status": "success",
        "completion_tokens": 1,
        "ttft": 0.5,
        "tpot": None,
    }

    assert is_slo_met(result, ttft_slo=0.5, tpot_slo=0.05)

    result["ttft"] = 0.51
    assert not is_slo_met(result, ttft_slo=0.5, tpot_slo=0.05)


def test_admission_metrics():
    results = [
        {"status": "success", "ttft": 0.2, "tpot": 0.03,
         "latency": 0.5, "completion_tokens": 11},
        {"status": "success", "ttft": 0.7, "tpot": 0.03,
         "latency": 1.0, "completion_tokens": 11},
        {"status": "rejected"},
        {"status": "timeout"},
        {"status": "failed"},
    ]

    metrics = compute_metrics(results, total_time=5.0, ttft_slo=0.5, tpot_slo=0.05)

    assert metrics["total_requests"] == 5
    assert metrics["successful_requests"] == 2
    assert metrics["slo_met_requests"] == 1
    assert metrics["rejected_requests"] == 1
    assert metrics["timeout_requests"] == 1
    assert metrics["failed_requests"] == 1
    assert metrics["unsuccessful_requests"] == 3

    assert metrics["success_rate"] == pytest.approx(0.4)
    assert metrics["failure_rate"] == pytest.approx(0.2)
    assert metrics["rejection_rate"] == pytest.approx(0.2)
    assert metrics["admission_timeout_rate"] == pytest.approx(0.2)
    assert metrics["unsuccessful_rate"] == pytest.approx(0.6)
    assert metrics["slo_attainment"] == pytest.approx(0.2)
    assert metrics["request_throughput"] == pytest.approx(0.4)
    assert metrics["goodput"] == pytest.approx(0.2)
