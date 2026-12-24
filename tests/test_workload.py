from src.workload import (
    generate_arrival_times,
    generate_request_types
)
import pytest

def test_arrival_order():
    arrivals = generate_arrival_times(100, 4.0)
    assert len(arrivals) == 100

    assert all(
        a < b
        for a, b in zip(arrivals, arrivals[1:])
    )

def test_empty_workload():
    arrivals = generate_arrival_times(0, 4.0)
    request_types = generate_request_types(0)

    assert arrivals == []
    assert request_types == []

@pytest.mark.parametrize(
    "rate",
    [-1.0, 0.0, float("inf"), float("nan")]
)
def test_invalid_request_rate(rate):
    with pytest.raises(ValueError):
        generate_arrival_times(10, rate)

def test_request_types():
    a = generate_request_types(100, seed=42)
    b = generate_request_types(100, seed=42)

    assert len(a) == 100
    assert all(
        rt in ["short", "medium", "long"]
        for rt in a
    )

    assert a == b