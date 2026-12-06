import json
import shutil
from pathlib import Path

import anthropic
import httpx2
import pytest

from listing_doctor import llm

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(autouse=True)
def temp_data(tmp_path, monkeypatch):
    """Every test works on a copy of data/ and never calls Claude unless it asks for fake_claude."""
    copy = tmp_path / "data"
    shutil.copytree(DATA, copy, ignore=shutil.ignore_patterns("saved"))
    monkeypatch.setenv("LISTING_DOCTOR_DATA", str(copy))
    monkeypatch.setenv("LISTING_DOCTOR_OFFLINE", "1")
    return copy


class FakeClaude:
    """Stands in for the Anthropic API at the HTTP level, so the real SDK code runs.

    Set `answers[SchemaName]` to a dict (returned as JSON), or to one of:
    "refusal", "cut_off", "server_error".
    """

    def __init__(self):
        self.answers: dict[str, object] = {}
        self.requests: list[dict] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.requests.append(body | {"_headers": dict(request.headers)})
        schema = body["output_config"]["format"]["schema"]["title"]
        answer = self.answers[schema]
        if answer == "server_error":
            return httpx2.Response(
                500, json={"type": "error", "error": {"type": "api_error", "message": "boom"}}
            )
        text, stop = json.dumps(answer), "end_turn"
        if answer == "refusal":
            text, stop = "", "refusal"
        if answer == "cut_off":
            text, stop = '{"suggested_price": 1', "max_tokens"
        content = [{"type": "text", "text": text}] if text else []
        return httpx2.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "content": content,
                "stop_reason": stop,
                "stop_sequence": None,
                "usage": {"input_tokens": 100, "output_tokens": 20},
            },
        )


@pytest.fixture
def fake_claude(monkeypatch):
    fake = FakeClaude()
    monkeypatch.setenv("LISTING_DOCTOR_OFFLINE", "0")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(fake.handle))
    monkeypatch.setattr(
        llm, "_client", anthropic.AsyncAnthropic(api_key="test-key", http_client=http, max_retries=0)
    )
    return fake
