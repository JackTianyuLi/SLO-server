import math
import random
from dataclasses import dataclass



def _validate_count(num_requests: int) -> None:
    if isinstance(num_requests, bool) or not isinstance(num_requests, int):
        raise TypeError("num_requests must be an integer")
    if num_requests < 0:
        raise ValueError("num_requests must be non-negative")


def generate_arrival_times(
    num_requests: int,
    request_rate: float,
    seed: int = 42,
) -> list[float]:
    """
    Generate arrival offsets in seconds
    using a Poisson arrival process.
    """
    arrival_times = []

    _validate_count(num_requests)
    if isinstance(request_rate, bool) or not isinstance(request_rate, (int, float)):
        raise TypeError("request_rate must be a number")
    if request_rate <= 0 or not math.isfinite(request_rate):
        raise ValueError("request_rate must be a positive number")

    rng = random.Random(seed)

    cumulative_time = 0.0

    for _ in range(num_requests):
        interval = rng.expovariate(request_rate)
        cumulative_time += interval
        if not math.isfinite(cumulative_time):
            raise OverflowError("arrival time exceeds the finite float range")
        arrival_times.append(cumulative_time)

    return arrival_times


@dataclass(frozen=True)
class RequestSpec:
    request_id: int
    arrival_time: float
    prompt: str
    prompt_tokens: int
    max_tokens: int
    request_type: str

    REQUEST_PROFILES = {
        "short": {
            "prompt_tokens": 64,
            "max_tokens": 64
        },
        "medium": {
            "prompt_tokens": 256,
            "max_tokens": 128
        },
        "long": {
            "prompt_tokens": 512,
            "max_tokens": 256
        }
    }


def generate_request_types(
    num_requests: int,
    seed: int = 42
) -> list[str]:
    """
    Generate a list of request types based on the defined profiles.
    """
    _validate_count(num_requests)

    rng = random.Random(seed)
    return rng.choices(
        population=["short", "medium", "long"],
        weights=[0.5, 0.3, 0.2],
        k=num_requests
    )


def count_prompt_tokens(
    tokenizer,
    prompt: str
) -> int:
    """
    Count the number of tokens in the prompt using the provided tokenizer.
    """
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string")

    messages = [{"role": "user", "content": prompt}]

    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    tokens = tokenizer.encode(
        formatted_prompt,
        add_special_tokens=False
    )

    return len(tokens)


def generate_prompt(
    tokenizer,
    request_id: int,
    target_tokens: int
) -> tuple[str, int]:

    prefix = f"Request {request_id}: Read the following text."
    filler = " data"
    prefix_tokens = count_prompt_tokens(tokenizer, prefix)

    if target_tokens < prefix_tokens:
        raise ValueError("Target tokens is less than prefix tokens")

    filler_tokens = target_tokens - prefix_tokens
    final_prompt = prefix + (filler * filler_tokens)
    actual_tokens = count_prompt_tokens(tokenizer, final_prompt)
    return final_prompt, actual_tokens


def generate_workload(
    tokenizer,
    num_requests: int,
    request_rate: float,
    seed: int = 42
) -> list[RequestSpec]:

    arrivals = generate_arrival_times(
        num_requests,
        request_rate,
        seed
    )

    request_types = generate_request_types(
        num_requests,
        seed + 1
    )

    workload = []

    for i, (arrival, request_type) in enumerate(
        zip(arrivals, request_types)
    ):

        profile = RequestSpec.REQUEST_PROFILES[request_type]

        prompt, actual_tokens = generate_prompt(
            tokenizer,
            request_id=i,
            target_tokens=profile["prompt_tokens"]
        )

        request_spec = RequestSpec(
            request_id=i,
            arrival_time=arrival,
            prompt=prompt,
            prompt_tokens=actual_tokens,
            max_tokens=profile["max_tokens"],
            request_type=request_type
        )
        workload.append(request_spec)

    return workload


if __name__ == "__main__":
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen2.5-1.5B-Instruct"
    )

    prompt = "Explain continuous batching."

    print("Raw tokens:", len(tokenizer.encode(prompt)))
    print("Chat tokens:", count_prompt_tokens(tokenizer, prompt))
    workload = generate_workload(
        tokenizer=tokenizer,
        num_requests=10,
        request_rate=4.0,
        seed=42
    )

    for request in workload:
        print(
            request.request_id,
            round(request.arrival_time, 3),
            request.request_type,
            request.prompt_tokens,
            request.max_tokens
        )