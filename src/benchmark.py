import asyncio
import time
import httpx

from .client import send_streaming_request
from .workload import RequestSpec

async def execute_request(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    request: RequestSpec,
    experiment_start: float
) -> dict:

    scheduled_time = experiment_start + request.arrival_time
    dispatch_time = time.perf_counter()

    arrival_delay = dispatch_time - scheduled_time

    try:
        result = await send_streaming_request(
            client=client,
            base_url=base_url,
            model=model,
            request_id=request.request_id,
            prompt=request.prompt,
            max_tokens=request.max_tokens
        )

        result["status"] = "success"
        result["request_type"] = request.request_type
        result["arrival_time"] = request.arrival_time
        result["arrival_delay"] = arrival_delay

        return result

    except (httpx.HTTPError, RuntimeError) as e:

        return {
            "request_id": request.request_id,
            "request_type": request.request_type,
            "arrival_time": request.arrival_time,
            "status": "failed",
            "error": str(e)
        }

async def run_benchmark(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    workload: list[RequestSpec]
) -> tuple[list[dict], float]:

    start = time.perf_counter()
    tasks = []

    for request in workload:

        scheduled_time = start + request.arrival_time
        delay = scheduled_time - time.perf_counter()
        await asyncio.sleep(max(0, delay))

        task = asyncio.create_task(
            execute_request(client, base_url, model, request, start)
        )
        tasks.append(task)

    results = await asyncio.gather(*tasks)

    total_time = time.perf_counter() - start

    return results, total_time
