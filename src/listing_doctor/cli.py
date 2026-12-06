"""Listing Doctor command line.

uv run listing-doctor list            show the sample listings
uv run listing-doctor review L001     review one listing, then approve / reject / edit
uv run listing-doctor web             open the web UI on http://127.0.0.1:8000
uv run listing-doctor eval            score the agents on every sample listing
uv run listing-doctor diagram         print the graph as a Mermaid diagram
"""

import argparse
import asyncio
import sys
import textwrap
import uuid

from langgraph.types import Command
from pydantic import ValidationError

from listing_doctor import store
from listing_doctor.config import llm_enabled, model
from listing_doctor.graph import build_graph
from listing_doctor.models import Edits
from listing_doctor.rules import MAX_TITLE_LEN

STATUS_TEXT = {
    "clean": "No problems found. Nothing to change.",
    "needs_manual_fix": (
        "Problems found, but there is no safe automatic fix. A person needs to rewrite this listing."
    ),
}


def mode_text() -> str:
    return f"Claude ({model()})" if llm_enabled() else "rules only (no ANTHROPIC_API_KEY)"


def _show(value) -> str:
    if isinstance(value, list):
        return "\n".join(f"      - {v}" for v in value)
    return f"      {value}"


def print_proposal(state: dict) -> None:
    proposal = state["proposal"]
    print(f"\nSupervisor plan: {' + '.join(state['plan'])} (run in parallel)")
    print(textwrap.fill(f"Why: {state['plan_reason']}", 100, subsequent_indent="     "))

    print(f"\nIssues found ({len(proposal['issues'])}):")
    for issue in proposal["issues"]:
        src = f"  [{issue['policy']}]" if issue.get("policy") else ""
        print(f"  {issue['severity'].upper():6} {issue['field']:11} {issue['message']}{src}")
    for agent, note in proposal["notes"].items():
        print(textwrap.fill(f"  note ({agent}): {note}", 100, subsequent_indent="      "))
    if proposal["tokens"]:
        print(f"  Claude tokens used: {proposal['tokens']:,}")

    if not proposal["changes"]:
        print("\n" + STATUS_TEXT[proposal["status"]])
        return
    print("\nProposed changes:")
    for field, change in proposal["changes"].items():
        print(f"  {field}:\n    old:\n{_show(change['old'])}\n    new:\n{_show(change['new'])}")
    if left := proposal["remaining_high"]:
        print(f"\nWarning: {len(left)} high-severity problem(s) remain after these changes:")
        for message in left:
            print(f"  - {message}")


def ask_decision() -> dict:
    """Ask until we get a valid answer. Ctrl-C / Ctrl-D count as reject."""
    try:
        while True:
            answer = input("\nApprove? [a]pprove / [r]eject / [e]dit title and price: ").strip().lower()
            if answer in ("a", "approve"):
                return {"action": "approve"}
            if answer in ("r", "reject"):
                return {"action": "reject"}
            if answer in ("e", "edit"):
                if edits := ask_edits():
                    return {"action": "edit", "changes": edits}
                print("  No edits typed, so nothing changed. Choose again.")
    except (EOFError, KeyboardInterrupt):
        print("\nNo answer, so the changes were rejected.")
        return {"action": "reject"}


def ask_edits() -> dict:
    """Optional new title and price, checked with the same model the graph uses."""
    edits = {}
    while title := input("  New title (Enter to keep proposed): ").strip():
        if len(title) <= MAX_TITLE_LEN:
            edits["title"] = title
            break
        print(f"  The title must be at most {MAX_TITLE_LEN} characters.")
    while price := input("  New price (Enter to keep proposed): ").strip():
        try:
            edits["price"] = Edits(price=float(price)).price  # > 0, not nan or inf
            break
        except (ValueError, ValidationError):
            print("  Please type a positive number, for example 24.99")
    return edits


async def review(listing_id: str, auto: str | None) -> int:
    listing_id = listing_id.strip().upper()
    if listing_id not in store.list_listing_ids():
        print(f"No listing with id {listing_id}. Run `listing-doctor list` to see the ids.")
        return 1
    print(f"Listing Doctor - reviewing {listing_id} - mode: {mode_text()}")
    graph = build_graph()
    config = {"configurable": {"thread_id": f"{listing_id}-{uuid.uuid4().hex[:8]}"}}

    state = await graph.ainvoke({"listing_id": listing_id}, config)
    print(f"Title: {state['listing']['title']}")
    print_proposal(state)
    if "__interrupt__" not in state:
        print("Nothing saved.")
        return 0

    decision = {"action": auto} if auto else ask_decision()
    state = await graph.ainvoke(Command(resume=decision), config)
    if state.get("saved_path"):
        print(f"\nSaved through the MCP tool save_listing: {state['saved_path']}")
    else:
        print("\nRejected. Nothing saved.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="listing-doctor", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="show the sample listings")
    r = sub.add_parser("review", help="review one listing")
    r.add_argument("listing_id", help="e.g. L001")
    choice = r.add_mutually_exclusive_group()
    choice.add_argument(
        "--approve", dest="auto", action="store_const", const="approve", help="approve without asking"
    )
    choice.add_argument(
        "--reject", dest="auto", action="store_const", const="reject", help="reject without asking"
    )
    w = sub.add_parser("web", help="start the web UI")
    w.add_argument("--port", type=int, default=8000)
    sub.add_parser("eval", help="score the agents on every sample listing")
    sub.add_parser("diagram", help="print the graph as a Mermaid diagram")
    args = parser.parse_args()

    if args.cmd == "list":
        for listing_id in store.list_listing_ids():
            print(listing_id, "-", store.get_listing(listing_id)["title"])
    elif args.cmd == "review":
        sys.exit(asyncio.run(review(args.listing_id, args.auto)))
    elif args.cmd == "web":
        import uvicorn

        print(f"Listing Doctor web UI: http://127.0.0.1:{args.port}  (mode: {mode_text()})")
        uvicorn.run("listing_doctor.api:app", host="127.0.0.1", port=args.port, log_level="warning")
    elif args.cmd == "eval":
        from listing_doctor.evaluate import main as eval_main

        sys.exit(asyncio.run(eval_main()))
    elif args.cmd == "diagram":
        print(build_graph().get_graph().draw_mermaid())
