import argparse
from collections.abc import Callable
import asyncio
import json
from pathlib import Path
import httpx
from transformers import AutoTokenizer
from datetime import datetime, timezone

from src.scheduler import (
    AdmissionController,
    fixed_cost,
    token_cost
)
from src.workload import RequestSpec, generate_workload
from src.benchmark import run_benchmark
from src.metrics import compute_metrics

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SLO-aware LLM Serving Benchmark")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--policy", choices=["direct", "fixed", "token"], default="direct")
    parser.add_argument("--capacity", type=int, default=None)
    parser.add_argument("--num-requests", type=int, default=100)
    parser.add_argument("--request-rate", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-queue-size", type=int, default=100)
    parser.add_argument("--queue-timeout", type=float, default=5.0)
    parser.add_argument("--ttft-slo", type=float, default=0.5)
    parser.add_argument("--tpot-slo", type=float, default=0.05)
    parser.add_argument("--output-dir", type=str, default="results")

    return parser.parse_args()

def build_policy(
    args: argparse.Namespace
) -> tuple[
    AdmissionController | None,
    Callable[[RequestSpec], int] | None
]:
    if args.policy == "direct":
        return None, None
    elif args.policy == "fixed" or args.policy == "token":
        controller = AdmissionController(args.capacity, max_queue_size=
                                       args.max_queue_size, queue_timeout=
                                       args.queue_timeout)
        if args.capacity is None:
            raise ValueError("Capacity must be specified for fixed or token policy.")
        if args.policy == "fixed":
            return controller, fixed_cost
        else:
            return controller, token_cost
    else:
        raise ValueError(f"Unknown policy: {args.policy}")

async def main(args: argparse.Namespace) -> tuple[list[dict], dict, float]:

    # 1. Build policy
    policy_controller, cost_function = build_policy(args)
    # 2. Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    # 3. Generate workload
    workload = generate_workload(
        num_requests=args.num_requests,
        request_rate=args.request_rate,
        seed=args.seed,
        tokenizer=tokenizer
    )
    # 4. Run benchmark
    async with httpx.AsyncClient(
        timeout=120.0,
        limits=httpx.Limits(
            max_connections=max(100, args.num_requests),
            max_keepalive_connections=20
        )
    ) as client:
        results, total_time = await run_benchmark(
            client=client,
            model=args.model,
            base_url=args.base_url,
            workload=workload,
            controller=policy_controller,
            cost_fn=cost_function
        )

    # 5. Compute metrics
    metrics = compute_metrics(results, total_time, ttft_slo=args.ttft_slo, tpot_slo=args.tpot_slo)
    # 6. Print metrics
    print("Benchmark Metrics:")
    for key, value in metrics.items():
        print(f"{key}: {value}")
    return results, metrics, total_time

def save_results(
    args: argparse.Namespace,
    results: list[dict],
    metrics: dict,
    total_time: float
) -> Path:

    # 1. Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 2. Generate timestamp
    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    # 3. Build filename
    policy_name = args.policy

    if args.policy != "direct":
        policy_name += f"_cap{args.capacity}"

    filename = (
        f"{policy_name}"
        f"_rate{args.request_rate}"
        f"_seed{args.seed}"
        f"_{timestamp}.json"
    )

    output_path = output_dir / filename

    # 4. Assemble experiment data
    data = {
        "timestamp": timestamp,
        "config": vars(args),
        "total_time": total_time,
        "metrics": metrics,
        "results": results
    }

    # 5. Write JSON file
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )

    # 6. Return file path
    return output_path

if __name__ == "__main__":
    args = parse_args()
    results, metrics, total_time = asyncio.run(main(args))

    output_path = save_results(
        args=args,
        results=results,
        metrics=metrics,
        total_time=total_time
    )

    print(f"Results saved to: {output_path}")