import httpx
import time
import json

async def send_streaming_request(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    request_id: int,
    prompt: str,
    max_tokens: int = 64,
    temperature: float = 0.0,
) -> dict:
    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True}
    }

    first_token_time = None
    last_token_time = None
    usage = None
    text_parts = []

    start = time.perf_counter()

    async with client.stream(
        "POST",
        f"{base_url}/v1/chat/completions",
        json=payload
    ) as response:

        response.raise_for_status()
        stream_completed = False
        async for line in response.aiter_lines():

            receive_time = time.perf_counter()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                stream_completed = True
                break

            chunk = json.loads(data)
            if chunk.get("usage") is not None:
                usage = chunk["usage"]

            # Usage Chunk probably does not have choices
            if not chunk.get("choices"):
                continue

            # Extract the generated content from the current chunk
            content = chunk["choices"][0]["delta"].get("content")

            if not content:
                continue
            last_token_time = receive_time
            
            text_parts.append(content)

            if first_token_time is None:
                first_token_time = receive_time
    if not stream_completed:
        raise RuntimeError("Incomplete streaming response")
    end = time.perf_counter()

    if usage is None:
        raise RuntimeError("Missing usage information")

    if first_token_time is None:
        raise RuntimeError("No generated content received")
    num_tokens = usage["completion_tokens"]
    ttft = first_token_time - start
    tpot = ((last_token_time - first_token_time) / (num_tokens - 1) if num_tokens > 1 else None)
    latency = end - start

    return {
        "request_id": request_id,
        "ttft": ttft,
        "tpot": tpot,
        "latency": latency,
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "text": "".join(text_parts)
    }