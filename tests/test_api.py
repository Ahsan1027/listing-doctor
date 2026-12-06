"""The web API, through FastAPI's test client."""

import json

import pytest
from fastapi.testclient import TestClient

from listing_doctor.api import app


@pytest.fixture
def client():
    return TestClient(app)


def stream(client, listing_id):
    res = client.post("/api/reviews", json={"listing_id": listing_id})
    assert res.status_code == 200
    return [json.loads(line) for line in res.text.splitlines()]


def test_page_and_status(client):
    assert "Listing Doctor" in client.get("/").text
    assert client.get("/api/status").json() == {"mode": "rules", "model": None}
    assert len(client.get("/api/listings").json()) == 10


def test_review_streams_each_step_then_approve(client, temp_data):
    events = stream(client, "l001")  # lower case is fine
    nodes = [e["node"] for e in events if e["event"] == "node"]
    assert nodes[:2] == ["load_listing", "supervisor"]
    assert set(nodes[2:5]) == {"title_agent", "policy_agent", "price_agent"}  # parallel, any order
    assert nodes[5] == "build_proposal"
    done = events[-1]
    assert done["event"] == "done" and done["waiting"] is True

    res = client.post(
        f"/api/reviews/{done['thread_id']}/decision",
        json={"action": "edit", "changes": {"title": "Steel Water Bottle 1L"}},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "saved" and body["listing"]["title"] == "Steel Water Bottle 1L"
    assert (temp_data / "saved" / "L001.json").exists()

    # The same review cannot be decided twice.
    again = client.post(f"/api/reviews/{done['thread_id']}/decision", json={"action": "approve"})
    assert again.status_code == 409


def test_clean_listing_is_not_waiting(client):
    done = stream(client, "L002")[-1]
    assert done["waiting"] is False and done["state"]["proposal"]["status"] == "clean"


def test_errors(client):
    assert client.post("/api/reviews", json={"listing_id": "L999"}).status_code == 404
    assert client.post("/api/reviews/nope/decision", json={"action": "approve"}).status_code == 404
    done = stream(client, "L005")[-1]
    bad = client.post(
        f"/api/reviews/{done['thread_id']}/decision", json={"action": "edit", "changes": {"price": -3}}
    )
    assert bad.status_code == 422
