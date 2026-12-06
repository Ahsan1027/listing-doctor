"""The Claude path, tested against a fake API (see conftest.FakeClaude).

The real Anthropic SDK, llm.ask and the agents run; only the HTTP answer is faked.
"""

import pytest

from listing_doctor import agents, llm, store
from listing_doctor.models import Route

ISSUE = {
    "field": "description",
    "severity": "low",
    "message": "Description is very short.",
    "policy": "bullets-and-description.md",
}


async def test_request_shape(fake_claude):
    fake_claude.answers["Route"] = {"agents": ["policy"], "reason": "ok"}
    answer = await llm.ask("system", "prompt", Route)

    assert answer.value == Route(agents=["policy"], reason="ok")
    assert answer.tokens == 120
    body = fake_claude.requests[0]
    assert body["model"] == "claude-opus-5-5"
    assert body["output_config"]["effort"] == "low"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["fallbacks"] == "default"
    assert "server-side-fallback" in body["_headers"]["anthropic-beta"]


async def test_no_fallback_param_for_models_without_it(fake_claude, monkeypatch):
    monkeypatch.setenv("LISTING_DOCTOR_MODEL", "claude-haiku-5-5")
    fake_claude.answers["Route"] = {"agents": ["policy"], "reason": "ok"}
    await llm.ask("system", "prompt", Route)
    assert "fallbacks" not in fake_claude.requests[0]


@pytest.mark.parametrize("bad", ["refusal", "cut_off"])
async def test_unusable_answers_raise_llm_error(fake_claude, bad):
    fake_claude.answers["Route"] = bad
    with pytest.raises(llm.LLMError):
        await llm.ask("system", "prompt", Route)


async def test_supervisor_cannot_skip_needed_agents(fake_claude):
    # Claude only asks for the policy agent, but L001 has title and price problems.
    fake_claude.answers["Route"] = {"agents": ["policy"], "reason": "Only claims matter."}
    listing = store.get_listing("L001")
    route, tokens = await agents.plan_agents(listing, store.get_competitor_prices("L001"))
    assert route.agents == ["title", "policy", "price"]
    assert "Rule checks added: price, title" in route.reason
    assert tokens == 120


async def test_supervisor_never_runs_price_without_offers(fake_claude):
    fake_claude.answers["Route"] = {"agents": ["title", "policy", "price"], "reason": "all"}
    route, _ = await agents.plan_agents(store.get_listing("L010"), [])
    assert route.agents == ["title", "policy"]


async def test_supervisor_falls_back_to_rules_when_claude_fails(fake_claude):
    fake_claude.answers["Route"] = "server_error"
    route, tokens = await agents.plan_agents(store.get_listing("L001"), store.get_competitor_prices("L001"))
    assert route.agents == ["title", "policy", "price"]
    assert "Claude call failed" in route.reason and tokens == 0


async def test_title_agent_uses_claude_title(fake_claude):
    fake_claude.answers["TitleAdvice"] = {
        "issues": [],
        "suggested_title": "Stainless Steel Water Bottle, 1L, Keeps Drinks Cold 24 Hours",
    }
    result = await agents.title_agent(store.get_listing("L001"))
    assert result.used_llm and result.title.startswith("Stainless Steel Water Bottle")
    assert result.tokens == 120


async def test_title_agent_rejects_claude_title_with_claims(fake_claude):
    fake_claude.answers["TitleAdvice"] = {"issues": [], "suggested_title": "Antibacterial Yoga Mat 6mm"}
    result = await agents.title_agent(store.get_listing("L003"))
    assert result.title is None  # the rule fix cannot remove claims either, so no title change
    assert "was not used" in result.notes


async def test_title_agent_keeps_a_clean_title(fake_claude):
    fake_claude.answers["TitleAdvice"] = {"issues": [], "suggested_title": "Some other title"}
    result = await agents.title_agent(store.get_listing("L002"))
    assert result.title is None


async def test_policy_agent_rewrite(fake_claude):
    fake_claude.answers["PolicyAdvice"] = {
        "issues": [ISSUE],
        "suggested_bullets": ["Light and gentle vitamin C serum", "Helps skin look brighter"],
        "suggested_description": "A vitamin C serum for daily use.",
    }
    result = await agents.policy_agent(store.get_listing("L004"))
    assert result.bullets == ["Light and gentle vitamin C serum", "Helps skin look brighter"]
    assert result.description == "A vitamin C serum for daily use."
    assert any(i.message == ISSUE["message"] for i in result.issues)  # Claude's new issue is kept
    assert "health-claims.md" in result.notes


async def test_policy_agent_rejects_rewrite_with_claims(fake_claude):
    fake_claude.answers["PolicyAdvice"] = {
        "issues": [],
        "suggested_bullets": ["Cures acne in days"],
        "suggested_description": "Nice serum.",
    }
    result = await agents.policy_agent(store.get_listing("L004"))
    assert "still had banned claims" in result.notes
    assert result.bullets is None  # rule fix: every bullet had a claim, so nothing safe to propose


async def test_policy_agent_ignores_empty_rewrite(fake_claude):
    fake_claude.answers["PolicyAdvice"] = {
        "issues": [],
        "suggested_bullets": [" "],
        "suggested_description": "",
    }
    result = await agents.policy_agent(store.get_listing("L003"))
    assert result.bullets is None and result.description is None


async def test_policy_agent_does_not_churn_clean_listing(fake_claude):
    fake_claude.answers["PolicyAdvice"] = {
        "issues": [],
        "suggested_bullets": ["Reworded bullet"],
        "suggested_description": "Reworded.",
    }
    result = await agents.policy_agent(store.get_listing("L002"))
    assert result.bullets is None and result.description is None


@pytest.mark.parametrize("price", [-5, 0, 0.01, 500])
async def test_price_agent_rejects_crazy_prices(fake_claude, price):
    fake_claude.answers["PriceAdvice"] = {"suggested_price": price, "reason": "trust me"}
    result = await agents.price_agent(store.get_listing("L005"), store.get_competitor_prices("L005"))
    assert result.price == 33.75  # market median
    assert "far outside the market" in result.notes


async def test_price_agent_uses_sane_claude_price(fake_claude):
    fake_claude.answers["PriceAdvice"] = {"suggested_price": 34.99, "reason": "Close to the median."}
    result = await agents.price_agent(store.get_listing("L005"), store.get_competitor_prices("L005"))
    assert result.price == 34.99 and result.used_llm


@pytest.mark.parametrize("failure", ["server_error", "refusal", "cut_off"])
async def test_agents_fall_back_to_rules_when_claude_fails(fake_claude, failure):
    for schema in ("TitleAdvice", "PolicyAdvice", "PriceAdvice"):
        fake_claude.answers[schema] = failure
    title = await agents.title_agent(store.get_listing("L001"))
    policy = await agents.policy_agent(store.get_listing("L001"))
    price = await agents.price_agent(store.get_listing("L001"), store.get_competitor_prices("L001"))
    assert title.title == "Stainless Steel Water Bottle 1L - Keeps Cold 24h"
    assert policy.bullets is not None
    assert price.price == 25.49
    assert all("Claude call failed" in r.notes for r in (title, policy, price))
