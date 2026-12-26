import asyncio
import pytest
import httpx

from src.benchmark import run_benchmark
from src.workload import RequestSpec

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
