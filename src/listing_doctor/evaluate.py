"""Scores the agents on every sample listing:  uv run listing-doctor eval

For each listing it runs the graph up to the approval step (nothing is saved) and checks:
- detection: did the review cite every policy we expect (data/eval_cases.json)?
- false alarms: issues citing a policy we did not expect (low severity ignored)
- fix: after applying the proposed changes, do the rule checks find any high issue left?
- price: is the final price inside the market range checked by the price rules?

Works in rules-only mode and with Claude, so the two can be compared.
"""

import json
import time
import uuid

from listing_doctor import rules
from listing_doctor.config import data_dir, llm_enabled, model
from listing_doctor.graph import build_graph


def score(case: dict, state: dict) -> dict:
    proposal, listing = state["proposal"], state["listing"]
    cited = {i["policy"] for i in proposal["issues"] if i.get("policy")}
    expected = set(case["policies"])
    unexpected = sorted(
        {
            i["policy"] or "?"
            for i in proposal["issues"]
            if i["severity"] != "low" and i.get("policy") not in expected
        }
    )
    fixed = dict(listing) | {f: c["new"] for f, c in proposal["changes"].items()}
    price_ok = not rules.check_price(fixed["price"], state["offers"])
    return {
        "id": listing["id"],
        "detected": len(expected & cited),
        "expected": len(expected),
        "missed": sorted(expected - cited),
        "false_alarms": unexpected,
        "high_left": len(proposal["remaining_high"]),
        "price_ok": price_ok,
        "status": proposal["status"],
        "tokens": proposal["tokens"],
    }


async def run() -> list[dict]:
    cases = json.loads((data_dir() / "eval_cases.json").read_text())
    graph = build_graph()
    rows = []
    for listing_id, case in cases.items():
        if listing_id.startswith("_"):
            continue
        start = time.perf_counter()
        config = {"configurable": {"thread_id": f"eval-{uuid.uuid4().hex}"}}
        state = await graph.ainvoke({"listing_id": listing_id}, config)  # stops before saving
        rows.append(score(case, state) | {"seconds": time.perf_counter() - start})
    return rows


def summary(rows: list[dict]) -> dict:
    expected = sum(r["expected"] for r in rows)
    return {
        "detection": sum(r["detected"] for r in rows) / expected if expected else 1.0,
        "false_alarms": sum(len(r["false_alarms"]) for r in rows),
        "fully_fixed": sum(r["high_left"] == 0 for r in rows),
        "price_ok": sum(r["price_ok"] for r in rows),
        "listings": len(rows),
        "tokens": sum(r["tokens"] for r in rows),
    }


async def main() -> int:
    mode = f"Claude ({model()})" if llm_enabled() else "rules only"
    print(f"Listing Doctor eval - mode: {mode}\n")
    rows = await run()
    print(f"{'id':5} {'detect':7} {'high left':10} {'price ok':9} {'status':22} {'secs':>5}  notes")
    for r in rows:
        notes = []
        if r["missed"]:
            notes.append("missed " + ", ".join(r["missed"]))
        if r["false_alarms"]:
            notes.append("unexpected " + ", ".join(r["false_alarms"]))
        print(
            f"{r['id']:5} {r['detected']}/{r['expected']:<5} {r['high_left']:<10} "
            f"{'yes' if r['price_ok'] else 'NO':9} {r['status']:22} {r['seconds']:5.1f}  {'; '.join(notes)}"
        )
    s = summary(rows)
    print(f"\nDetection: {s['detection']:.0%} of expected policy problems found")
    print(f"False alarms: {s['false_alarms']}")
    print(f"Fully fixed (no high issue left after the proposed changes): {s['fully_fixed']}/{s['listings']}")
    print(f"Price inside market range after changes: {s['price_ok']}/{s['listings']}")
    if s["tokens"]:
        print(f"Claude tokens used: {s['tokens']:,}")
    return 0
