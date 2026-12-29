import asyncio
import time
from unittest import result
import httpx

from .client import send_streaming_request
from .workload import RequestSpec
from collections.abc import Callable

from .scheduler import (
    AdmissionController,
    AdmissionRejected,
    AdmissionTimeout
)


async def execute_request(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    request: RequestSpec,
    experiment_start: float,
    controller: AdmissionController | None = None,
    cost_fn: Callable[[RequestSpec], int] | None = None
) -> dict:
    if (controller is None) != (cost_fn is None):
        raise ValueError(
            "controller and cost_fn must be provided together"
        )
    scheduled_time = experiment_start + request.arrival_time
    arrival_time = time.perf_counter()

    arrival_delay = max(0.0, arrival_time - scheduled_time)

    cost = cost_fn(request) if cost_fn is not None else 0

    acquired = False
    queue_time = 0.0

    metadata = {
        "request_id": request.request_id,
        "request_type": request.request_type,
        "arrival_time": request.arrival_time,
        "arrival_delay": arrival_delay,
        "cost": cost
    }
    try:
        if controller is not None:
            await controller.acquire(cost)
            acquired = True

        dispatch_time = time.perf_counter()

        if controller is not None:
            queue_time = dispatch_time - arrival_time

        result = await send_streaming_request(
            client=client,
            base_url=base_url,
            model=model,
            request_id=request.request_id,
            prompt=request.prompt,
            max_tokens=request.max_tokens
        )

        pre_dispatch_delay = max(0.0, dispatch_time - scheduled_time)
        #result["request_type"] = request.request_type
        #result["arrival_time"] = request.arrival_time
        #result["arrival_delay"] = arrival_delay
        
        result["service_ttft"] = result["ttft"]
        result["service_latency"] = result["latency"]
        result["ttft"] += pre_dispatch_delay
        result["latency"] += pre_dispatch_delay
        result.update(metadata)
        result["queue_time"] = queue_time
        result["status"] = "success"
        return result

    except AdmissionRejected as e:
        return {
            **metadata,
            "queue_time": 0.0,
            "status": "rejected",
            "error": str(e)
        }
    except AdmissionTimeout as e:
        return {
            **metadata,
            "queue_time": time.perf_counter() - arrival_time,
            "status": "timeout",
            "error": str(e)
        }
    except (httpx.HTTPError, RuntimeError) as e:
        return {
            **metadata,
            "queue_time": queue_time,
            "status": "failed",
            "error": str(e)
        }
    finally:
        if acquired and controller is not None:
            await controller.release(cost)

async def run_benchmark(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    workload: list[RequestSpec],
    controller: AdmissionController | None = None,
    cost_fn: Callable[[RequestSpec], int] | None = None
) -> tuple[list[dict], float]:

    start = time.perf_counter()
    tasks = []

    for request in workload:

        scheduled_time = start + request.arrival_time
        delay = scheduled_time - time.perf_counter()
        await asyncio.sleep(max(0, delay))

        task = asyncio.create_task(
            execute_request(client, base_url, model, request, start, controller, cost_fn)
        )
        tasks.append(task)

    results = await asyncio.gather(*tasks)

    total_time = time.perf_counter() - start

    return results, total_time
