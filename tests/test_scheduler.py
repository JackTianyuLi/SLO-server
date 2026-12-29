import asyncio
import pytest

from src.scheduler import (
    AdmissionController,
    AdmissionRejected,
    AdmissionTimeout
)

@pytest.mark.asyncio
async def test_fifo_admission():

    controller = AdmissionController(capacity=10)
    await controller.acquire(8)
    task_a = asyncio.create_task(controller.acquire(4))
    await asyncio.sleep(0)
    task_b = asyncio.create_task(controller.acquire(2))
    await asyncio.sleep(0)

    assert controller.used == 8
    assert not task_a.done()
    assert not task_b.done()

    await controller.release(2)
    await asyncio.wait_for(task_a, timeout=1.0)
    assert controller.used == 10
    assert not task_b.done()

    await controller.release(4)
    await asyncio.wait_for(task_b, timeout=1.0)

    assert controller.used == 8

    await controller.release(2)
    assert controller.used == 6

    await controller.release(6)
    assert controller.used == 0
    assert len(controller.waiters) == 0

@pytest.mark.asyncio
async def test_cancelled_waiter():
    controller = AdmissionController(capacity=10)
    await controller.acquire(8)
    task_a = asyncio.create_task(controller.acquire(4))
    await asyncio.sleep(0)
    task_b = asyncio.create_task(controller.acquire(2))
    await asyncio.sleep(0)

    assert controller.used == 8
    assert not task_a.done()
    assert not task_b.done()

    task_a.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task_a

    await asyncio.wait_for(task_b, timeout=1.0)

    assert controller.used == 10
    assert len(controller.waiters) == 0

    await controller.release(2)
    assert controller.used == 8

    await controller.release(8)
    assert controller.used == 0

@pytest.mark.asyncio
async def test_queue_full():

    controller = AdmissionController(
        capacity=10,
        max_queue_size=1
    )

    await controller.acquire(8)

    task_a = asyncio.create_task(
        controller.acquire(4)
    )

    await asyncio.sleep(0)

    assert len(controller.waiters) == 1

    with pytest.raises(
        AdmissionRejected,
        match="Queue is full"
    ):
        await controller.acquire(2)

    assert controller.used == 8
    assert len(controller.waiters) == 1

    await controller.release(8)
    await asyncio.wait_for(task_a, timeout=1.0)

    assert controller.used == 4

    await controller.release(4)

    assert controller.used == 0
    assert len(controller.waiters) == 0

@pytest.mark.asyncio
async def test_admission_timeout():

    controller = AdmissionController(
        capacity=10,
        queue_timeout=0.05
    )

    await controller.acquire(8)

    with pytest.raises(
        AdmissionTimeout,
        match="Admission queue timeout"
    ):
        await controller.acquire(4)

    assert controller.used == 8
    assert len(controller.waiters) == 0

    await controller.release(8)
    assert controller.used == 0

@pytest.mark.asyncio
async def test_oversized_request():
    controller = AdmissionController(capacity=10)
    with pytest.raises(
        AdmissionRejected,
        match="Request cost exceeds capacity"
    ):
        await controller.acquire(11)
    assert controller.used == 0
    assert len(controller.waiters) == 0

