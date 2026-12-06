"""Runs the full graph, including the real MCP server (as a subprocess)."""

import json
import uuid

import pytest
from langgraph.types import Command
from pydantic import ValidationError

from listing_doctor.graph import build_graph
from listing_doctor.mcp_client import MCPToolError, call_tool


def config(thread_id=None):
    return {"configurable": {"thread_id": thread_id or uuid.uuid4().hex}}


async def test_mcp_tools():
    assert (await call_tool("get_listing", listing_id="L002"))["price"] == 24.99
    assert (await call_tool("get_competitor_prices", listing_id="L010"))["offers"] == []
    with pytest.raises(MCPToolError, match="No listing"):
        await call_tool("get_listing", listing_id="NOPE")


async def test_mcp_save_rejects_unknown_ids_and_bad_listings(temp_data):
    good = await call_tool("get_listing", listing_id="L002")
    for bad in ({**good, "id": "../../evil"}, {**good, "price": -1}, {**good, "title": " "}, {"id": "L002"}):
        with pytest.raises(MCPToolError):
            await call_tool("save_listing", listing=bad)
    assert not (temp_data / "saved").exists()


async def test_pauses_for_approval_then_saves(temp_data):
    graph, cfg = build_graph(), config()
    state = await graph.ainvoke({"listing_id": "L001"}, cfg)

    assert "__interrupt__" in state  # paused, waiting for a human
    assert state["plan"] == ["title", "policy", "price"]
    assert state["proposal"]["status"] == "waiting_for_approval"
    assert set(state["proposal"]["changes"]) == {"title", "bullets", "price"}
    assert not (temp_data / "saved").exists()  # nothing saved before approval

    state = await graph.ainvoke(Command(resume={"action": "approve"}), cfg)
    saved = json.loads((temp_data / "saved" / "L001.json").read_text())
    assert saved == state["saved_listing"]
    assert saved["price"] == 25.49
    assert saved["title"] == "Stainless Steel Water Bottle 1L - Keeps Cold 24h"


async def test_human_edit_wins(temp_data):
    graph, cfg = build_graph(), config()
    await graph.ainvoke({"listing_id": "L005"}, cfg)
    await graph.ainvoke(Command(resume={"action": "edit", "changes": {"price": 39.99}}), cfg)
    assert json.loads((temp_data / "saved" / "L005.json").read_text())["price"] == 39.99


@pytest.mark.parametrize(
    "bad",
    [
        {"action": "edit", "changes": {"price": -1}},
        {"action": "edit", "changes": {"title": ""}},
        {"action": "edit", "changes": {"id": "../x"}},
        {"action": "maybe"},
        "yes",
    ],
)
async def test_bad_decisions_are_refused(temp_data, bad):
    graph, cfg = build_graph(), config()
    await graph.ainvoke({"listing_id": "L005"}, cfg)
    with pytest.raises(ValidationError):
        await graph.ainvoke(Command(resume=bad), cfg)
    assert not (temp_data / "saved").exists()


async def test_reject_saves_nothing(temp_data):
    graph, cfg = build_graph(), config()
    await graph.ainvoke({"listing_id": "L006"}, cfg)
    state = await graph.ainvoke(Command(resume={"action": "reject"}), cfg)
    assert state.get("saved_path") is None
    assert not (temp_data / "saved").exists()


async def test_clean_listing_without_prices_skips_price_agent():
    state = await build_graph().ainvoke({"listing_id": "L010"}, config())
    assert state["plan"] == ["policy"]
    assert state["proposal"]["status"] == "clean"
    assert "__interrupt__" not in state  # nothing to approve


async def test_problems_without_safe_fix_need_a_human():
    state = await build_graph().ainvoke({"listing_id": "L004"}, config())
    assert state["proposal"]["status"] == "needs_manual_fix"
    assert sum(i["severity"] == "high" for i in state["proposal"]["issues"]) >= 5


async def test_reusing_a_thread_does_not_mix_listings():
    graph = build_graph()
    await graph.ainvoke({"listing_id": "L001"}, config("same"))
    state = await graph.ainvoke({"listing_id": "L009"}, config("same"))
    assert state["listing"]["id"] == "L009"
    assert [r["agent"] for r in state["results"]] == ["policy"]
    assert state["proposal"]["changes"] == {}


async def test_full_graph_with_claude(fake_claude, temp_data):
    fake_claude.answers = {
        "Route": {"agents": ["policy", "price"], "reason": "Claims and a high price."},
        "PolicyAdvice": {"issues": [], "suggested_bullets": None, "suggested_description": None},
        "PriceAdvice": {"suggested_price": 34.99, "reason": "Close to the median."},
    }
    graph, cfg = build_graph(), config()
    state = await graph.ainvoke({"listing_id": "L005"}, cfg)

    assert state["plan"] == ["policy", "price"]
    assert state["proposal"]["changes"] == {"price": {"old": 64.0, "new": 34.99}}
    assert state["proposal"]["tokens"] == 3 * 120  # supervisor + policy + price
    await graph.ainvoke(Command(resume={"action": "approve"}), cfg)
    assert json.loads((temp_data / "saved" / "L005.json").read_text())["price"] == 34.99
