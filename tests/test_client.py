import json
import pytest
import httpx

from src.client import send_streaming_request


@pytest.mark.asyncio
async def test_send_streaming_request():

    chunks = [
        {
            "choices": [
                {"delta": {"role": "assistant", "content": ""}}
            ]
        },
        {
            "choices": [
                {"delta": {"content": "Hello"}}
            ]
        },
        {
            "choices": [
                {"delta": {"content": " world"}}
            ]
        },
        {
            "choices": [],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "total_tokens": 12
            }
        }
    ]

    sse = "".join(
        f"data: {json.dumps(chunk)}\n\n"
        for chunk in chunks
    )

    sse += "data: [DONE]\n\n"

    def handler(request):
        return httpx.Response(
            status_code=200,
            text=sse,
            headers={"Content-Type": "text/event-stream"}
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        result = await send_streaming_request(
            client=client,
            base_url="http://test-server",
            model="test-model",
            request_id=0,
            prompt="Test prompt"
        )

    assert result["request_id"] == 0
    assert result["prompt_tokens"] == 10
    assert result["completion_tokens"] == 2
    assert result["text"] == "Hello world"
    assert result["ttft"] >= 0
    assert result["tpot"] >= 0
    assert result["latency"] >= result["ttft"]

@pytest.mark.asyncio
async def test_http_error():

    def handler(request):
        return httpx.Response(status_code=500)

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await send_streaming_request(
                client=client,
                base_url="http://test-server",
                model="test-model",
                request_id=0,
                prompt="Test prompt"
            )

@pytest.mark.asyncio
async def test_incomplete_stream():
    chunk = {
        "choices": [
            {"delta": {"content": "Hello"}}
        ]
    }
    sse = f"data: {json.dumps(chunk)}\n\n"

    def handler(request):
        return httpx.Response(
            status_code=200,
            text=sse,
            headers={"Content-Type": "text/event-stream"}
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        with pytest.raises(RuntimeError,
        match="Incomplete streaming response"
        ):
            await send_streaming_request(
                client=client,
                base_url="http://test-server",
                model="test-model",
                request_id=0,
                prompt="Test prompt"
            )   

@pytest.mark.asyncio
async def test_missing_usage():
    chunk = {
        "choices": [
            {"delta": {"content": "Hello"}}
        ]
    }
    sse = f"data: {json.dumps(chunk)}\n\n"
    sse += "data: [DONE]\n\n"

    def handler(request):
        return httpx.Response(
            status_code=200,
            text=sse,
            headers={"Content-Type": "text/event-stream"}
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        with pytest.raises(RuntimeError,
        match="Missing usage information"
        ):
            await send_streaming_request(
                client=client,
                base_url="http://test-server",
                model="test-model",
                request_id=0,
                prompt="Test prompt"
            )