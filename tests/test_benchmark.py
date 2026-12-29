import asyncio
import pytest
import httpx

from src.benchmark import run_benchmark
from src.workload import RequestSpec
from src.scheduler import (
    AdmissionController,
    fixed_cost,
    token_cost
)

@pytest.mark.asyncio
async def test_open_loop_benchmark(monkeypatch):

    async def mock_send_streaming_request(**kwargs):

        await asyncio.sleep(0.5)

        return {
            "request_id": kwargs["request_id"],
            "ttft": 0.05,
            "tpot": 0.02,
            "latency": 0.5,
            "prompt_tokens": 64,
            "completion_tokens": 16,
            "text": "Mock response"
        }

    monkeypatch.setattr(
        "src.benchmark.send_streaming_request",
        mock_send_streaming_request
    )

    workload = [
        RequestSpec(
            request_id=i,
            arrival_time=i * 0.1,
            prompt="Test prompt",
            prompt_tokens=64,
            max_tokens=64,
            request_type="short"
        )
        for i in range(3)
    ]

    async with httpx.AsyncClient() as client:

        results, total_time = await run_benchmark(
            client=client,
            base_url="http://test-server",
            model="test-model",
            workload=workload
        )

    assert len(results) == 3
    assert all(result["status"] == "success" for result in results)
    assert [r['request_id'] for r in results] == [0, 1, 2]  # Ensure that the request IDs are correct
    assert 1.2 > total_time >= 0.7 # Ensure that the tasks are executed in parallel and the total time is less than the sum of individual delays

@pytest.mark.asyncio
async def test_request_failure_isolation(monkeypatch):

    async def mock_send_streaming_request(**kwargs):

        await asyncio.sleep(0.1)

        if kwargs["request_id"] == 1:
            raise httpx.ReadTimeout("Simulated timeout")

        return {
            "request_id": kwargs["request_id"],
            "ttft": 0.05,
            "tpot": 0.02,
            "latency": 0.1,
            "prompt_tokens": 64,
            "completion_tokens": 16,
            "text": "Mock response"
        }

    monkeypatch.setattr(
        "src.benchmark.send_streaming_request",
        mock_send_streaming_request
    )

    workload = [
        RequestSpec(
            request_id=i,
            arrival_time=i * 0.1,
            prompt="Test prompt",
            prompt_tokens=64,
            max_tokens=64,
            request_type="short"
        )
        for i in range(3)
    ]

    async with httpx.AsyncClient() as client:
    
        results, total_time = await run_benchmark(
            client=client,
            base_url="http://test-server",
            model="test-model",
            workload=workload
        )

    assert len(results) == 3
    status_list = [result["status"] for result in results]
    assert status_list.count("success") == 2
    assert status_list.count("failed") == 1
    assert results[1]["status"] == "failed"
    assert "Simulated timeout" in results[1]["error"]

@pytest.mark.asyncio
async def test_fixed_concurrency_integration(monkeypatch):
    active = 0
    peak_active = 0

    async def mock_send_streaming_request(**kwargs):
        nonlocal active, peak_active

        active += 1
        peak_active = max(peak_active, active)

        try:
            await asyncio.sleep(0.05)

            return {
                "request_id": kwargs["request_id"],
                "ttft": 0.01,
                "tpot": 0.002,
                "latency": 0.05,
                "prompt_tokens": 64,
                "completion_tokens": 16,
                "text": "Mock response"
            }

        finally:
            active -= 1

    monkeypatch.setattr(
        "src.benchmark.send_streaming_request",
        mock_send_streaming_request
    )

    workload = [
        RequestSpec(
            request_id=i,
            arrival_time=0.0,
            prompt="Test prompt",
            prompt_tokens=64,
            max_tokens=64,
            request_type="short"
        )
        for i in range(5)
    ]
    controller = AdmissionController(capacity=2)
    cost_fn = fixed_cost
    results, total_time = await run_benchmark(
        client=httpx.AsyncClient(),
        base_url="http://test-server",
        model="test-model",
        workload=workload,
        controller=controller,
        cost_fn=cost_fn
    )
    assert len(results) == 5
    assert all(r["status"] == "success" for r in results)
    assert peak_active == 2
    assert controller.used == 0
    assert len(controller.waiters) == 0
    assert any(r["queue_time"] > 0.01 for r in results)


@pytest.mark.asyncio
async def test_token_budget_integration(monkeypatch):

    workload = [
        RequestSpec(
            request_id=0,
            arrival_time=0.0,
            prompt="Long prompt",
            prompt_tokens=512,
            max_tokens=256,
            request_type="long"
        )
    ] + [
        RequestSpec(
            request_id=i,
            arrival_time=0.0,
            prompt="Short prompt",
            prompt_tokens=64,
            max_tokens=64,
            request_type="short"
        )
        for i in [1, 2]
    ]

    active_cost = 0
    peak_cost = 0

    costs = {
        r.request_id: token_cost(r)
        for r in workload
    }

    async def mock_send_streaming_request(**kwargs):
        nonlocal active_cost, peak_cost

        request_id = kwargs["request_id"]
        cost = costs[request_id]

        active_cost += cost
        peak_cost = max(peak_cost, active_cost)

        try:
            await asyncio.sleep(0.05)

            # Simulate inference failure for the long request
            if request_id == 0:
                raise httpx.ReadTimeout(
                    "Simulated inference timeout"
                )

            return {
                "request_id": request_id,
                "ttft": 0.01,
                "tpot": 0.002,
                "latency": 0.05,
                "prompt_tokens": 64,
                "completion_tokens": 16,
                "text": "Mock response"
            }

        finally:
            active_cost -= cost

    monkeypatch.setattr(
        "src.benchmark.send_streaming_request",
        mock_send_streaming_request
    )

    controller = AdmissionController(capacity=800)

    async with httpx.AsyncClient() as client:
        results, total_time = await run_benchmark(
            client=client,
            base_url="http://test-server",
            model="test-model",
            workload=workload,
            controller=controller,
            cost_fn=token_cost
        )

    # Verify success and failure records
    assert len(results) == 3
    assert [r["request_id"] for r in results] == [0, 1, 2]

    assert [r["status"] for r in results] == [
        "failed", "success", "success"
    ]

    assert "Simulated inference timeout" in results[0]["error"]

    # Verify capacity constraint
    assert peak_cost <= controller.capacity
    assert peak_cost == 768

    # Verify resource cleanup
    assert active_cost == 0
    assert controller.used == 0
    assert len(controller.waiters) == 0