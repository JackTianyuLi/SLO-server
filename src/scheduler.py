import asyncio
from collections import deque
import math
from .workload import RequestSpec

class AdmissionController:

    def __init__(self, capacity: int, max_queue_size: int = 100, queue_timeout: float = 5.0):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if max_queue_size < 0:
            raise ValueError("max_queue_size must be non-negative")
        if not math.isfinite(queue_timeout) or queue_timeout <= 0:
            raise ValueError("queue_timeout must be positive and finite")

        self.capacity = capacity
        self.used = 0
        self.max_queue_size = max_queue_size
        self.queue_timeout = queue_timeout
        self.condition = asyncio.Condition()
        self.waiters = deque()

    async def acquire(self, cost: int) -> None:
        if cost <= 0:
            raise ValueError("Invalid request cost")
        if cost > self.capacity:
            raise AdmissionRejected("Request cost exceeds capacity")

        ticket = object()
        async with self.condition:
            if not self.waiters and self.used + cost <= self.capacity:
                self.used += cost
                return
            if len(self.waiters) >= self.max_queue_size:
                raise AdmissionRejected("Queue is full")
            self.waiters.append(ticket)
            try:
                async with asyncio.timeout(self.queue_timeout):
                    await self.condition.wait_for(
                        lambda: self.waiters[0] is ticket
                        and self.used + cost <= self.capacity # added cost exceeds capacity check
                    )
                self.waiters.popleft()
                self.used += cost
                if self.waiters and self.used < self.capacity:
                    self.condition.notify_all()
            except TimeoutError as e:
                raise AdmissionTimeout(
                    "Admission queue timeout"
                ) from e
            finally:
                if ticket in self.waiters:
                    self.waiters.remove(ticket)
                    self.condition.notify_all() # remove the ticket and notify others if cancelled           

    async def release(self, cost: int) -> None:
        async with self.condition:
            if cost <= 0 or cost > self.used:
                raise ValueError("Invalid release cost")

            self.used -= cost
            if self.waiters:
                self.condition.notify_all()

class AdmissionRejected(RuntimeError):
    pass


class AdmissionTimeout(TimeoutError):
    pass

def fixed_cost(request: RequestSpec) -> int:
    return 1

def token_cost(
    request: RequestSpec,
    alpha: int = 1
) -> int:
    if alpha <= 0:
        raise ValueError("alpha must be positive")

    return request.prompt_tokens + alpha * request.max_tokens