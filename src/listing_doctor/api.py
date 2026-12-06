"""Web API and UI.  Start with:  uv run listing-doctor web

POST /api/reviews streams the graph's progress as NDJSON (one JSON object per line),
so the page can show each agent finishing live. The graph then waits at
human_review until POST /api/reviews/{thread_id}/decision.
"""

import json
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel

from listing_doctor import store
from listing_doctor.config import llm_enabled, model
from listing_doctor.graph import build_graph
from listing_doctor.models import Decision

WEB_DIR = Path(__file__).parent / "web"

app = FastAPI(title="Listing Doctor", version="0.2.0")
graph = build_graph()  # one in-memory checkpointer for this process


class ReviewRequest(BaseModel):
    listing_id: str


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def _line(payload: dict) -> str:
    return json.dumps(payload) + "\n"


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/status")
def status():
    return {"mode": "claude" if llm_enabled() else "rules", "model": model() if llm_enabled() else None}


@app.get("/api/listings")
def listings():
    return [store.get_listing(i) for i in store.list_listing_ids()]


@app.post("/api/reviews")
async def start_review(req: ReviewRequest):
    listing_id = req.listing_id.strip().upper()
    if listing_id not in store.list_listing_ids():
        raise HTTPException(404, f"No listing with id {listing_id!r}")
    thread_id = uuid.uuid4().hex
    config = _config(thread_id)

    async def events():
        yield _line({"event": "start", "thread_id": thread_id, "listing_id": listing_id})
        try:
            async for chunk in graph.astream({"listing_id": listing_id}, config, stream_mode="updates"):
                for node, update in chunk.items():
                    if node != "__interrupt__":
                        yield _line({"event": "node", "node": node, "update": update or {}})
            snapshot = await graph.aget_state(config)
            values = snapshot.values
            yield _line(
                {
                    "event": "done",
                    "thread_id": thread_id,
                    "waiting": "human_review" in snapshot.next,
                    "state": {
                        k: values.get(k) for k in ("listing", "offers", "plan", "plan_reason", "proposal")
                    },
                }
            )
        except Exception as exc:  # report to the page instead of cutting the stream
            yield _line({"event": "error", "message": f"{type(exc).__name__}: {exc}"})

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.post("/api/reviews/{thread_id}/decision")
async def decide(thread_id: str, decision: Decision):
    config = _config(thread_id)
    snapshot = await graph.aget_state(config)
    if not snapshot.values:
        raise HTTPException(404, "Unknown review")
    if "human_review" not in snapshot.next:
        raise HTTPException(409, "This review is not waiting for a decision")

    state = await graph.ainvoke(Command(resume=decision.model_dump(exclude_none=True)), config)
    if state.get("saved_path"):
        return {"status": "saved", "saved_path": state["saved_path"], "listing": state["saved_listing"]}
    return {"status": "rejected"}
