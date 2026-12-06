# Listing Doctor

[![tests](https://github.com/Ahsan1027/listing-doctor/actions/workflows/tests.yml/badge.svg)](https://github.com/Ahsan1027/listing-doctor/actions/workflows/tests.yml)

A multi-agent assistant that reviews e-commerce product listings, built with **LangGraph** and **Claude**.

A supervisor picks which specialist agents a listing needs, and they run **in parallel**. The title
agent fixes the title, the policy agent checks claims against policy notes it **retrieves (RAG)**, and
the price agent compares the price with competitors. Data goes in and out through an **MCP server**.
Nothing is saved until a **human approves** the changes, in the terminal or in a small **web UI**
that shows the agents working live.

All data in this repo is made up. The policy notes are short summaries written for this demo, not
official marketplace policy.

![Review in the web UI](docs/review.png)

## How it works

```mermaid
flowchart TD
    start([start]) --> load[load_listing<br/>MCP: get_listing, get_competitor_prices]
    load --> sup{supervisor<br/>picks the agents}
    sup -- Send --> title[title agent]
    sup -- Send --> policy[policy agent<br/>RAG over policy notes]
    sup -- Send --> price[price agent]
    title --> proposal[build_proposal<br/>merge + re-check]
    policy --> proposal
    price --> proposal
    proposal --> review{{human_review<br/>LangGraph interrupt}}
    review -->|approve / edit| save[save<br/>MCP: save_listing]
    review -->|reject, or nothing to approve| finish([end])
    save --> finish
```

| Part | What it does |
| --- | --- |
| **Supervisor** | Claude picks the agents a listing needs (structured output). Rule checks then add any agent they say is required, so Claude can add work but never skip a real problem. LangGraph's `Send` API runs the chosen agents in parallel, and a reducer merges their results. |
| **Title agent** | Rule checks (length, ALL CAPS, promo words, special characters, keyword stuffing), then Claude writes a cleaner title, or keeps the title if it is already good. |
| **Policy agent** | Finds banned claims: pesticide claims ("kills 99.9% of germs"), medical claims ("cures acne"), shop talk ("free shipping"). Retrieval is hybrid: every policy file a rule check points to, plus the best BM25 matches for the listing text (a LangChain retriever). Claude rewrites bullets and description and cites the policy file. |
| **Price agent** | Compares the price with competitor offers (min / median / max). If it is far off, Claude suggests a price with a reason. |
| **MCP server** | `get_listing`, `get_competitor_prices`, `save_listing`, built with the MCP Python SDK (FastMCP). The graph uses it as its data layer through `langchain-mcp-adapters`, one stdio session per step. `save_listing` validates everything it is sent. |
| **Human approval** | `interrupt()` pauses the graph with the proposal. A person approves, rejects or edits it, and the graph resumes from its checkpoint with `Command(resume=...)`. Edits are validated with Pydantic before anything is saved. |

### Claude's output is never trusted blindly

Each agent runs the same three steps:

1. **Rule checks** find problems. They are fast, free, and always run.
2. **Claude** writes the fix using **structured outputs**, so its answer always parses into a Pydantic model.
3. **The rules check Claude's answer again.** A rewrite that still has a banned claim is dropped. So is a price that is not positive or is far outside the market. Neither is shown as a fix. On top of that, the final proposal lists every high-severity problem that would **remain** after the change.

If Claude refuses, gets cut off, times out or returns an error, that agent falls back to a simple rule
fix and says so in its notes. A review never crashes because of the model. With no API key at all,
everything runs in **rules-only mode**, so you can try the whole flow and run the tests for free.

## Run it

Needs Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env                  # optional: add your ANTHROPIC_API_KEY

uv run listing-doctor web             # web UI on http://127.0.0.1:8000
uv run listing-doctor review L001     # same flow in the terminal
uv run listing-doctor eval            # score the agents on all sample listings
uv run listing-doctor list            # the 10 sample listings
uv run pytest                         # 63 tests, no API calls
```

The proposal screen, where every field can be edited before you approve:

![Proposed changes](docs/proposal.png)

Terminal version (rules-only mode, shortened):

```text
Listing Doctor - reviewing L001 - mode: rules only (no ANTHROPIC_API_KEY)
Title: BEST SELLER!!! Stainless Steel Water Bottle 1L - FREE SHIPPING - Keeps Cold 24h

Supervisor plan: title + policy + price (run in parallel)

Issues found (8):
  MEDIUM title       ALL CAPS words: BEST, SELLER, FREE, SHIPPING.  [title-rules.md]
  HIGH   title       Promotional phrases: best seller, free shipping.  [title-rules.md]
  MEDIUM bullets     Shop talk "#1" in: #1 water bottle on the market  [bullets-and-description.md]
  HIGH   price       Price 39.99 is 57% above the market median 25.49.  [pricing-rules.md]
  ...

Proposed changes:
  title:
    old:
      BEST SELLER!!! Stainless Steel Water Bottle 1L - FREE SHIPPING - Keeps Cold 24h
    new:
      Stainless Steel Water Bottle 1L - Keeps Cold 24h
  ...

Approve? [a]pprove / [r]eject / [e]dit title and price:
```

## Evaluation

`listing-doctor eval` runs every sample listing up to the approval step (nothing is saved) and checks
it against [`data/eval_cases.json`](data/eval_cases.json):

- **detection:** were the expected policy problems found?
- **false alarms:** were problems flagged that should not have been?
- **fixed:** would any high-severity problem remain after the proposed changes?
- **price:** does the final price land inside the market range?

| Metric | Rules only | With Claude (`claude-opus-5-5`) |
| --- | --- | --- |
| Expected problems detected | 100% | 100% |
| Fully fixed (no high-severity problem left) | 7 / 10 | **10 / 10** |
| Price inside market range | 10 / 10 | 10 / 10 |
| False alarms | 0 | 1 |
| Time per listing | ~0.3 s | ~3 to 9 s |
| Claude tokens, all 10 listings | 0 | ~35,000 |

Rules alone leave 3 listings with medical or pesticide claims, such as "Antibacterial Yoga Mat Kills
99.9% of Germs". Rules can find these claims but cannot rewrite the sentence. With Claude, all 10
listings end up clean, and the rules double-check every rewrite. The one Claude false alarm is an
extra issue it reported on L004 without citing a policy file. CI runs the rules-only eval on every
push, so no API key is needed there.

## Tests

63 tests, all offline:

- **Rules and RAG:** the false alarms the rules must avoid ("treat hole" on a dog toy, "lid prevents spills", "USB-C to USB-C").
- **Claude path:** a fake Anthropic API at the HTTP level, so the real SDK and `llm.ask` run. It covers request shape, refusals, cut-off answers, server errors, claims Claude left in, crazy prices, and a supervisor that tries to skip agents.
- **Graph:** the real MCP server runs as a subprocess. It covers interrupt and resume, approve, edit and reject, bad decisions, reusing a thread, and a full run with fake Claude answers.
- **Web API:** the FastAPI endpoints, the streamed progress events, and the error codes.

## Project layout

```text
data/
  listings.json            10 fake listings, each with a different problem
  competitor_prices.csv    fake competitor offers
  policies/*.md            short policy notes used for RAG
  eval_cases.json          expected findings for the eval
src/listing_doctor/
  graph.py                 LangGraph workflow: supervisor, Send fan-out, reducer, interrupt
  agents.py                supervisor plan + title / policy / price agents
  rules.py                 rule checks, used to find problems and to check Claude's answers
  rag.py                   LangChain text splitter + BM25 retriever, hybrid policy context
  llm.py                   Claude calls: structured outputs, refusal fallbacks, token count
  mcp_server.py            MCP server (FastMCP)
  mcp_client.py            MCP client via langchain-mcp-adapters
  api.py, web/index.html   FastAPI backend (streams progress as NDJSON) and the web UI
  evaluate.py              the eval
  cli.py                   command line
tests/                     rules, RAG, Claude path, MCP, graph, web API
```

## Design choices

- **Rules and Claude together.** Rules are cheap and predictable but cannot rewrite a sentence. Claude can, but needs checking. Each does the part it is good at, and the rules double-check Claude.
- **The supervisor plans once, then the agents run in parallel.** The three agents do not depend on each other, so a sequential "ask the supervisor after each agent" loop would only add latency and cost.
- **BM25 instead of embeddings.** With a handful of policy notes, keyword search plus "always include the files the rules point to" is accurate enough, needs no embedding model, and runs offline.
- **MCP as the data layer.** Agents never touch files directly. Swapping the fake data for a real store or marketplace API would only change the MCP server.

## Limits and next steps

- The checkpointer is in memory, so a paused review does not survive a restart. A SQLite or Postgres checkpointer would fix that.
- The rules are simple patterns, not a full policy engine.
- Next: let Claude call the MCP tools itself (tool use) for the price agent, add more eval cases, and record a demo GIF.

## Tech

Python 3.12, LangGraph, LangChain (retriever, text splitter, MCP adapters), Claude API (Anthropic SDK,
structured outputs), MCP Python SDK, FastAPI, Pydantic, pytest, ruff, GitHub Actions.

## License

MIT
