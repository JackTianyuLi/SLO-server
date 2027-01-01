# SLO-Aware LLM Serving: Token-Budget-Based Admission Control

An independent ML systems project investigating how application-level admission control improves service-level objective (SLO) goodput under heterogeneous LLM inference workloads.

## Key Results

Under a high-load workload of 64 requests per second, token-budget-based admission control achieved:

- **2.66× SLO goodput** compared with direct vLLM serving.
- **49.9% higher SLO goodput** compared with tuned fixed-concurrency admission control.
- **47.1% lower mean P95 time per output token (TPOT)** compared with direct serving.
- **73.0% SLO attainment**, compared with 38.2% for direct serving and 51.0% for fixed concurrency.

These results are averaged across three independent workload seeds. The formal evaluation consists of **27 benchmark runs and 5,400 requests**.

![SLO Goodput](results/figures/goodput.png)

## Motivation

Maximizing LLM inference throughput does not necessarily maximize user-perceived service quality. Under high request loads, increasing concurrency may improve aggregate token throughput while degrading individual request latency.

This project investigates whether a lightweight, token-budget-based admission controller can improve the number of requests satisfying latency SLOs without modifying the underlying inference engine.

## System Architecture

```mermaid
flowchart TD
    A[Experiment CLI] --> B[Workload Generator]
    B --> C[Async Benchmark Runner]

    C --> D[Direct Serving]
    C --> E[Fixed Concurrency]
    C --> F[Token Budget]

    E --> G[FIFO Admission Controller]
    F --> G

    D --> H[Streaming HTTP Client]
    G --> H

    H <-->|OpenAI-compatible API / SSE| I[vLLM Inference Backend]

    H --> J[Request-level Metrics]
    G --> J

    J --> K[JSON Experiment Results]
    K --> L[Statistical Analysis and Visualization]
```

### Core Components

| Component | Description |
|---|---|
| Workload Generator | Reproducible Poisson arrivals and heterogeneous request lengths |
| Streaming Client | Asynchronous HTTP requests and SSE response parsing |
| Admission Controller | Weighted resource accounting, FIFO queueing, bounded queues, and admission timeouts |
| Benchmark Runner | Open-loop request scheduling and concurrent execution |
| Evaluation | TTFT, TPOT, throughput, goodput, SLO attainment, and request outcomes |

## Admission Control Policies

### Direct Serving

Requests are dispatched directly to the vLLM backend without external admission restrictions.

### Fixed Concurrency

Each request consumes one unit of capacity, regardless of its input or expected output length.

### Token-Budget-Based Admission Control

Each request is assigned an estimated resource cost:

```text
Request cost = Prompt tokens + Maximum output tokens
```

A request is admitted only when sufficient token budget is available.

The controller implements:

- Strict FIFO admission.
- Asynchronous resource acquisition and release.
- Bounded waiting queues.
- Admission timeout and rejection handling.
- Resource cleanup following request failures and cancellation.

The token budget is an application-level resource proxy rather than a direct measurement of GPU memory or KV cache consumption.

## Benchmark Methodology

### Environment

- Model: `Qwen/Qwen2.5-1.5B-Instruct`
- Inference backend: vLLM 0.33.0
- Precision: BF16
- Maximum model length: 1024 tokens
- GPU memory utilization: 0.5
- Prefix caching: disabled
- Execution environment: Google Colab GPU

### Workload

Requests arrive according to a Poisson process with a configurable arrival rate.

| Request type | Sampling probability | Prompt tokens | Maximum output tokens |
|---|---:|---:|---:|
| Short | 50% | 64 | 64 |
| Medium | 30% | 256 | 128 |
| Long | 20% | 512 | 256 |

The workload generator uses reproducible random seeds. Actual generation length may be shorter than the configured maximum.

### Evaluation Metrics

- **TTFT:** Time to first generated token, including application-level waiting.
- **TPOT:** Average time per output token after the first token, estimated from streaming responses.
- **Throughput:** Successfully completed requests per second.
- **Goodput:** SLO-compliant requests per second.
- **SLO Attainment:** Fraction of all offered requests satisfying both latency SLOs.

A successful request is SLO-compliant when:

```text
TTFT <= 500 ms
TPOT <= 50 ms
```

Rejected requests, admission timeouts, and failed requests are counted as non-compliant.

### Experimental Protocol

The initial pilot experiments identified SLO degradation at high offered loads. Admission capacities were selected using a separate calibration workload before formal evaluation.

Formal evaluation settings:

| Parameter | Value |
|---|---|
| Offered request rates | 16, 32, 64 req/s |
| Requests per run | 200 |
| Workload seeds | 202, 303, 404 |
| Fixed concurrency capacity | 32 |
| Token budget capacity | 21,760 |
| Admission queue timeout | 400 ms |
| Total benchmark runs | 27 |

Policy execution order was rotated across experiments to reduce systematic ordering effects. Experimental parameters were frozen before formal evaluation.

## Experimental Results

### SLO Goodput

Mean ± standard deviation across three workload seeds, in requests per second.

| Offered load | Direct | Fixed | Token Budget |
|---|---:|---:|---:|
| 16 req/s | 12.29 ± 2.38 | 11.31 ± 0.28 | **14.61 ± 0.53** |
| 32 req/s | **20.61 ± 3.68** | 19.52 ± 2.17 | 19.25 ± 4.49 |
| 64 req/s | 9.50 ± 7.07 | 16.84 ± 5.45 | **25.25 ± 9.65** |

### SLO Attainment

![SLO Attainment](results/figures/slo_attainment.png)

### Latency Analysis

![TTFT](results/figures/p95_ttft.png)

![TPOT](results/figures/p95_tpot.png)

At 64 req/s, token-budget admission control reduced mean P95 TPOT from 74.42 ms to 39.34 ms compared with direct serving, while increasing mean P95 TTFT from 429.07 ms to 536.84 ms.

This demonstrates the trade-off between reducing decode-stage contention and introducing application-level queueing latency.

### Admission Trade-offs

![Request Outcomes](results/figures/request_outcomes.png)

| Metric at 64 req/s | Direct | Fixed | Token Budget |
|---|---:|---:|---:|
| Success rate | 100.00% | 52.00% | 85.17% |
| SLO attainment | 38.17% | 51.00% | 73.00% |
| Admission timeout rate | 0.00% | 48.00% | 14.83% |

Token-budget admission control improves SLO goodput under the evaluated high-load condition, but does not universally outperform other policies at lower loads.

## Repository Structure

```text
SLO-server/
├── src/
│   ├── benchmark.py
│   ├── client.py
│   ├── metrics.py
│   ├── scheduler.py
│   └── workload.py
├── scripts/
│   ├── run_benchmark.py
│   └── analyze_results.py
├── tests/
│   ├── test_benchmark.py
│   ├── test_client.py
│   ├── test_metrics.py
│   ├── test_scheduler.py
│   └── test_workload.py
├── results/
│   ├── formal/
│   ├── figures/
│   └── summary.csv
└── README.md
```

## Usage

### Start the Inference Backend

With a compatible vLLM GPU environment:

```bash
VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve \
    Qwen/Qwen2.5-1.5B-Instruct \
    --host 127.0.0.1 \
    --port 8000 \
    --dtype bfloat16 \
    --max-model-len 1024 \
    --gpu-memory-utilization 0.5 \
    --enforce-eager \
    --disable-prefix-caching
```

### Run a Benchmark

```bash
python -m scripts.run_benchmark \
    --policy token \
    --capacity 21760 \
    --num-requests 200 \
    --request-rate 64 \
    --seed 202 \
    --queue-timeout 0.4 \
    --ttft-slo 0.5 \
    --tpot-slo 0.05
```

Supported policies: `direct`, `fixed`, and `token`.

### Reproduce the Formal Benchmark

Start the vLLM backend and perform a short warm-up before
running the formal experiment suite.

```bash
python -m scripts.run_formal --dry-run

python -m scripts.run_formal \
    --output-dir results/reproduced
```

The experiment suite runs all 27 policy, load, and seed
combinations without overwriting the original results.

### Reproduce the Analysis

The original formal benchmark results are included in `results/formal/`. Summary statistics and figures can be regenerated without GPU access.

```bash
python -m scripts.analyze_results
```

### Run Tests

```bash
python -m pytest -q
```

The test suite covers streaming response handling, workload reproducibility, asynchronous request execution, admission control, cancellation, failure isolation, and metric computation.

## Limitations and Future Work

- Evaluation is limited to a single model, single GPU, and synthetic workloads.
- Token costs approximate resource demand rather than measuring actual GPU execution costs.
- Actual output lengths may differ from requested maximum output lengths.
- The fixed admission timeout does not dynamically estimate each request's remaining SLO budget.
- Strict FIFO may cause head-of-line blocking and unfavorable outcomes for larger requests.
- The finite benchmark duration and limited number of seeds introduce measurement variability.
- The capacity settings are independently calibrated and do not establish an exactly resource-matched comparison.

Potential extensions include adaptive admission budgets, deadline-aware scheduling, realistic workload traces, and GPU-aware resource estimation.

## Installation

Python 3.12 is recommended for the benchmark client.

```bash
conda create -n slo-serving python=3.12 -y
conda activate slo-serving
pip install -r requirements.txt
```

The benchmark client, unit tests, and offline result analysis
do not require a GPU. Running the inference benchmark requires
a separately configured vLLM backend.