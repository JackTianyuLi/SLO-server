import numpy as np

def is_slo_met(
    result: dict,
    ttft_slo: float,
    tpot_slo: float
) -> bool:
    if result["status"] != "success":
        return False
    if not 0 <= result["ttft"] <= ttft_slo:
        return False
    if result["tpot"] is None:
        return result["completion_tokens"] == 1
    return 0 <= result["tpot"] <= tpot_slo

def percentile(
    values: list[float],
    q: float
) -> float | None:

    if not values:
        return None

    return float(np.percentile(values, q))

def compute_metrics(
    results: list[dict],
    total_time: float,
    ttft_slo: float,
    tpot_slo: float
) -> dict:

    if not np.isfinite(total_time) or total_time <= 0:
        raise ValueError("total_time must be finite and positive")

    successful = [
        r for r in results
        if r["status"] == "success"
    ]

    slo_met = [
        r for r in results
        if is_slo_met(r, ttft_slo, tpot_slo)
    ]

    # Count requests
    total_requests = len(results)
    successful_requests = len(successful)
    slo_compliant_requests = len(slo_met)

    # Extract latency values
    latency_values = [r["latency"] for r in successful]
    ttft_values = [r["ttft"] for r in successful]
    tpot_values = [r["tpot"] for r in successful if r["tpot"] is not None]    

    # Calculate throughput and goodput
    throughput = successful_requests / total_time if total_time > 0 else 0
    goodput = slo_compliant_requests / total_time if total_time > 0 else 0
    token_throughput = sum(r["completion_tokens"] for r in successful) / total_time if total_time > 0 else 0
    # Calculate success and SLO attainment rates
    success_rate = successful_requests / total_requests if total_requests > 0 else None

    slo_attainment_rate = slo_compliant_requests / total_requests if total_requests > 0 else None

    return {
        "total_requests": total_requests,
        "successful_requests": successful_requests,
        "failed_requests": total_requests - successful_requests,
        "slo_met_requests": slo_compliant_requests,

        "success_rate": success_rate,
        "slo_attainment": slo_attainment_rate,

        "request_throughput": throughput,
        "token_throughput": token_throughput,
        "goodput": goodput,

        "p50_ttft": percentile(ttft_values, 50),
        "p95_ttft": percentile(ttft_values, 95),
        "p50_tpot": percentile(tpot_values, 50),
        "p95_tpot": percentile(tpot_values, 95),
        "p50_latency": percentile(latency_values, 50),
        "p95_latency": percentile(latency_values, 95)
    }