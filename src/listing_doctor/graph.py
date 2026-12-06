"""The LangGraph workflow.

    load_listing -> supervisor -> title / policy / price agents (in parallel)
                 -> build_proposal -> human_review -> save

- load_listing and save talk to the MCP server.
- The supervisor picks the agents; LangGraph's Send API runs them in parallel,
  and their results are merged by a reducer.
- human_review pauses the graph with interrupt(). Nothing is saved until a person
  approves. Resume with Command(resume={"action": "approve" | "reject" | "edit", ...}).
"""

from typing import Annotated, Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from listing_doctor import agents, rules
from listing_doctor.mcp_client import call, mcp_tools
from listing_doctor.models import AgentResult, Decision

FIELDS = ("title", "bullets", "description", "price")


def merge_results(old: list[dict] | None, new: list[dict] | None) -> list[dict]:
    """Reducer for parallel agent results. Sending None clears the list (new run)."""
    if new is None:
        return []
    return (old or []) + new


class DoctorState(TypedDict, total=False):
    listing_id: str
    listing: dict
    offers: list[dict]
    plan: list[str]
    plan_reason: str
    plan_tokens: int
    results: Annotated[list[dict], merge_results]  # one AgentResult per agent
    proposal: dict
    decision: dict
    saved_path: str | None
    saved_listing: dict | None


async def load_listing(state: DoctorState) -> dict:
    async with mcp_tools() as tools:  # one MCP session for both calls
        listing = await call(tools, "get_listing", listing_id=state["listing_id"])
        prices = await call(tools, "get_competitor_prices", listing_id=state["listing_id"])
    # Start clean, even if this thread was used before.
    return {
        "listing": listing,
        "offers": prices["offers"],
        "results": None,
        "proposal": {},
        "decision": {},
        "saved_path": None,
        "saved_listing": None,
    }


async def supervisor(state: DoctorState) -> dict:
    route, tokens = await agents.plan_agents(state["listing"], state["offers"])
    return {"plan": route.agents, "plan_reason": route.reason, "plan_tokens": tokens}


def fan_out(state: DoctorState) -> list[Send]:
    """Run every planned agent at the same time."""
    return [Send(f"{name}_agent", state) for name in state["plan"]]


async def title_node(state: DoctorState) -> dict:
    return {"results": [(await agents.title_agent(state["listing"])).model_dump()]}


async def policy_node(state: DoctorState) -> dict:
    return {"results": [(await agents.policy_agent(state["listing"])).model_dump()]}


async def price_node(state: DoctorState) -> dict:
    return {"results": [(await agents.price_agent(state["listing"], state["offers"])).model_dump()]}


def build_proposal(state: DoctorState) -> dict:
    listing = state["listing"]
    changes, issues, notes = {}, [], {}
    results = [AgentResult(**r) for r in state.get("results", [])]
    for result in sorted(results, key=lambda r: agents.AGENT_ORDER.index(r.agent)):
        issues += [i.model_dump() for i in result.issues]
        if result.notes:
            notes[result.agent] = result.notes
        for field in FIELDS:
            value = getattr(result, field)
            if value is not None and field not in changes:
                changes[field] = {"old": listing[field], "new": value}
    high = sum(1 for i in issues if i["severity"] == "high")
    if changes:
        status = "waiting_for_approval"
    elif high:
        status = "needs_manual_fix"  # problems found, but no safe automatic fix
    else:
        status = "clean"
    tokens = state.get("plan_tokens", 0) + sum(r.tokens for r in results)
    # Re-check the listing as it would look after the changes, so the reviewer
    # knows what the proposal does NOT fix.
    after = listing | {field: change["new"] for field, change in changes.items()}
    remaining = [
        i.message
        for i in rules.check_title(after["title"]) + rules.check_claims(after)
        if i.severity == "high"
    ]
    return {
        "proposal": {
            "listing_id": listing["id"],
            "status": status,
            "changes": changes,
            "issues": issues,
            "remaining_high": remaining,
            "notes": notes,
            "tokens": tokens,
        }
    }


def human_review(state: DoctorState) -> dict:
    proposal = state["proposal"]
    if proposal["status"] != "waiting_for_approval":
        return {"decision": {"action": "none", "reason": proposal["status"]}}
    # Pauses here. The value passed to Command(resume=...) comes back as `answer`.
    answer = interrupt({"question": "Approve these changes?", "proposal": proposal})
    decision = Decision.model_validate(answer)  # rejects bad input before anything is saved
    return {"decision": decision.model_dump(exclude_none=True)}


def after_review(state: DoctorState) -> Literal["save", "__end__"]:
    return "save" if state["decision"]["action"] in ("approve", "edit") else END


async def save(state: DoctorState) -> dict:
    updated = dict(state["listing"])
    for field, change in state["proposal"]["changes"].items():
        updated[field] = change["new"]
    if state["decision"]["action"] == "edit":  # the human's own values win
        updated.update(state["decision"].get("changes", {}))
    async with mcp_tools() as tools:
        result = await call(tools, "save_listing", listing=updated)
    return {"saved_path": result["path"], "saved_listing": updated}


def build_graph(checkpointer=None):
    g = StateGraph(DoctorState)
    g.add_node("load_listing", load_listing)
    g.add_node("supervisor", supervisor)
    g.add_node("title_agent", title_node)
    g.add_node("policy_agent", policy_node)
    g.add_node("price_agent", price_node)
    g.add_node("build_proposal", build_proposal)
    g.add_node("human_review", human_review)
    g.add_node("save", save)

    g.add_edge(START, "load_listing")
    g.add_edge("load_listing", "supervisor")
    g.add_conditional_edges("supervisor", fan_out, ["title_agent", "policy_agent", "price_agent"])
    for name in ("title_agent", "policy_agent", "price_agent"):
        g.add_edge(name, "build_proposal")  # waits for all parallel agents
    g.add_edge("build_proposal", "human_review")
    g.add_conditional_edges("human_review", after_review, ["save", END])
    g.add_edge("save", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())
