import pytest

from listing_doctor import rules, store
from listing_doctor.rag import get_retriever, policy_context


def messages(issues):
    return " | ".join(i.message for i in issues)


def test_title_promo_caps_and_special_chars():
    issues = rules.check_title(store.get_listing("L001")["title"])
    text = messages(issues)
    assert "best seller" in text and "free shipping" in text
    assert "ALL CAPS" in text
    assert "Special characters" in text


def test_title_keyword_stuffing():
    assert "repeated words: case" in messages(rules.check_title(store.get_listing("L006")["title"]))


def test_clean_titles_have_no_issues():
    for listing_id in ("L002", "L005", "L009"):
        assert rules.check_title(store.get_listing(listing_id)["title"]) == []


def test_unit_caps_are_allowed():
    assert rules.check_title("Headlamp LED USB-C IPX4") == []


def test_pesticide_claims():
    issues = rules.check_claims(store.get_listing("L003"))
    assert {i.policy for i in issues} == {"pesticide-claims.md"}
    assert any(i.field == "bullets" for i in issues)


def test_health_claims():
    text = messages(rules.check_claims(store.get_listing("L004")))
    assert "cures" in text and "fda approved" in text and "doctors recommend" in text


@pytest.mark.parametrize(
    "text",
    [
        "Treat hole to keep dogs busy",
        "Lid prevents spills",
        "The glue cures in 24 hours",
        "Treats your dog to fun",
    ],
)
def test_everyday_words_are_not_health_claims(text):
    assert rules.check_claims({"title": text}) == []


@pytest.mark.parametrize(
    "text", ["Gummies Treats Insomnia", "Cures acne fast", "Prevents hair loss", "FDA approved formula"]
)
def test_health_claims_are_caught(text):
    assert rules.check_claims({"title": text})


def test_every_claim_in_a_text_is_reported():
    found = " ".join(
        i.message for i in rules.check_claims({"title": "Serum Cures Acne and Removes Wrinkles"})
    )
    assert "cures acne" in found and "removes wrinkles" in found


def test_units_are_not_keyword_stuffing():
    title = "USB-C Cable USB-C to USB-C, 2m"
    assert rules.check_title(title) == []
    assert rules.clean_title(title) == title


def test_clean_title_never_returns_text_for_an_all_promo_title():
    assert rules.clean_title("BEST SELLER!!! SALE") == ""


def test_shop_talk_in_title():
    assert "money back" in rules.check_title("The Best Bottle, Money Back Guaranteed")[0].message


def test_price_sanity():
    offers = store.get_competitor_prices("L005")
    assert rules.price_is_sane(34.99, offers)
    assert not rules.price_is_sane(0, offers) and not rules.price_is_sane(-5, offers)
    assert not rules.price_is_sane(500, offers)


def test_price_too_high_and_too_low():
    high = rules.check_price(64.0, store.get_competitor_prices("L005"))
    low = rules.check_price(3.49, store.get_competitor_prices("L007"))
    assert high[0].severity == "high" and "above" in high[0].message
    assert "below" in low[0].message
    assert rules.check_price(24.99, store.get_competitor_prices("L002")) == []
    assert rules.check_price(18.99, []) == []


def test_clean_title():
    assert rules.clean_title(store.get_listing("L001")["title"]) == (
        "Stainless Steel Water Bottle 1L - Keeps Cold 24h"
    )


def test_policy_search_finds_the_right_note():
    retriever = get_retriever()
    assert retriever.invoke("kills germs antibacterial")[0].metadata["source"] == "pesticide-claims.md"
    assert retriever.invoke("cures acne FDA approved")[0].metadata["source"] == "health-claims.md"
    assert retriever.invoke("zzzz qqqq") == []
    assert retriever.invoke("the and of") == []  # stopwords only


def test_policy_context_always_includes_flagged_policies():
    docs = policy_context("bamboo cutting board", {"pricing-rules.md"})
    assert "pricing-rules.md" in {d.metadata["source"] for d in docs}
