"""Fast rule checks. They run with or without Claude, and they are easy to test.

They are also used to double-check Claude's answers.
"""

import re
import statistics

from listing_doctor.models import Issue

MAX_TITLE_LEN = 200
PROMO_PHRASES = [
    "best seller",
    "free shipping",
    "hot deal",
    "sale",
    "cheap",
    "#1",
    "order now",
    "money back",
    "guaranteed",
    "the best",
]
SPECIAL_CHARS = set("!$?~*")
ALLOWED_CAPS = {"LED", "USB", "USB-C", "BPA", "IPX4", "UV", "XL", "XXL", "TV", "HD", "4K", "FDA"}

PESTICIDE_PATTERNS = [
    r"anti-?bacterial",
    r"anti-?microbial",
    r"anti-?viral",
    r"kills? (?:\S+ ){0,3}(?:germs|bacteria|viruses)",
    r"99\.9\s?%",
    r"mold resistant",
]
# Medical words only count before a condition, so "lid prevents spills",
# "treat hole" or "the glue cures in 24 hours" are not flagged.
CONDITIONS = (
    r"acne|wrinkles?|insomnia|anxiety|depression|pain|disease|illness|infections?|eczema|"
    r"arthritis|diabetes|cancer|hair loss|colds?|flu|covid|stress|inflammation"
)
HEALTH_PATTERNS = [
    rf"\b(?:cures?|treats?|heals?|prevents?|reduces?|removes?)\s+(?:\w+\s+){{0,2}}?(?:{CONDITIONS})\b",
    r"fda approved",
    r"doctors? recommend",
]
SHOP_TALK_PATTERNS = [r"free shipping", r"money back", r"guaranteed", r"#1", r"\bthe best\b", r"order now"]


def _has(patterns: list[str], text: str) -> list[str]:
    low = text.lower()
    found = [m.group(0) for p in patterns for m in re.finditer(p, low)]
    return list(dict.fromkeys(found))  # unique, in order


def _promo_in(text: str) -> list[str]:
    low = text.lower()
    return [p for p in PROMO_PHRASES if re.search(rf"(?<!\w){re.escape(p)}(?!\w)", low)]


def _is_plain_word(word: str) -> bool:
    """Plain words can be keyword stuffing. Units and models like USB-C or 15 cannot."""
    return len(word) > 2 and word.isalpha()


def check_title(title: str) -> list[Issue]:
    issues = []
    if not title.strip():
        return [Issue(field="title", severity="high", policy="title-rules.md", message="Title is empty.")]
    if len(title) > MAX_TITLE_LEN:
        issues.append(
            Issue(
                field="title",
                severity="high",
                policy="title-rules.md",
                message=f"Title is {len(title)} characters, limit is {MAX_TITLE_LEN}.",
            )
        )
    caps = [
        w
        for w in re.findall(r"[A-Za-z][A-Za-z0-9-]*", title)
        if len(w) > 2 and w.isupper() and w not in ALLOWED_CAPS
    ]
    if caps:
        issues.append(
            Issue(
                field="title",
                severity="medium",
                policy="title-rules.md",
                message=f"ALL CAPS words: {', '.join(caps)}.",
            )
        )
    if promo := _promo_in(title):
        issues.append(
            Issue(
                field="title",
                severity="high",
                policy="title-rules.md",
                message=f"Promotional phrases: {', '.join(promo)}.",
            )
        )
    if special := sorted({c for c in title if c in SPECIAL_CHARS}):
        issues.append(
            Issue(
                field="title",
                severity="medium",
                policy="title-rules.md",
                message=f"Special characters: {' '.join(special)}",
            )
        )
    words = [w for w in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", title.lower()) if _is_plain_word(w)]
    repeated = sorted({w for w in words if words.count(w) >= 3})
    if repeated:
        issues.append(
            Issue(
                field="title",
                severity="medium",
                policy="title-rules.md",
                message=f"Keyword stuffing, repeated words: {', '.join(repeated)}.",
            )
        )
    return issues


def check_claims(listing: dict) -> list[Issue]:
    """Pesticide, health and shop-talk claims in title, bullets and description."""
    issues = []
    parts = [("title", listing.get("title", "")), ("description", listing.get("description", ""))]
    parts += [("bullets", b) for b in listing.get("bullets", [])]
    for field, text in parts:
        for found in _has(PESTICIDE_PATTERNS, text):
            issues.append(
                Issue(
                    field=field,
                    severity="high",
                    policy="pesticide-claims.md",
                    message=f'Pesticide claim "{found}" in: {text}',
                )
            )
        for found in _has(HEALTH_PATTERNS, text):
            issues.append(
                Issue(
                    field=field,
                    severity="high",
                    policy="health-claims.md",
                    message=f'Medical claim "{found}" in: {text}',
                )
            )
        if field != "title":  # check_title already reports promo words in titles
            for found in _has(SHOP_TALK_PATTERNS, text):
                issues.append(
                    Issue(
                        field=field,
                        severity="medium",
                        policy="bullets-and-description.md",
                        message=f'Shop talk "{found}" in: {text}',
                    )
                )
    return issues


def price_stats(offers: list[dict]) -> dict | None:
    prices = [o["price"] for o in offers]
    if not prices:
        return None
    return {
        "min": min(prices),
        "median": round(statistics.median(prices), 2),
        "max": max(prices),
        "count": len(prices),
    }


def check_price(price: float, offers: list[dict], high: float = 1.2, low: float = 0.8) -> list[Issue]:
    stats = price_stats(offers)
    if not stats:
        return []
    if price > stats["median"] * high:
        pct = round((price / stats["median"] - 1) * 100)
        return [
            Issue(
                field="price",
                severity="high",
                policy="pricing-rules.md",
                message=f"Price {price} is {pct}% above the market median {stats['median']}.",
            )
        ]
    if price < stats["median"] * low:
        pct = round((1 - price / stats["median"]) * 100)
        return [
            Issue(
                field="price",
                severity="medium",
                policy="pricing-rules.md",
                message=f"Price {price} is {pct}% below the market median {stats['median']}.",
            )
        ]
    return []


def price_is_sane(price: float, offers: list[dict]) -> bool:
    """Used to reject a suggested price that is far outside the market."""
    stats = price_stats(offers)
    if price <= 0:
        return False
    return not stats or stats["min"] * 0.5 <= price <= stats["max"] * 1.5


# ---- Simple fixes used when Claude is not available ----


def clean_title(title: str) -> str:
    out = title
    for phrase in PROMO_PHRASES:
        out = re.sub(rf"(?<!\w){re.escape(phrase)}(?!\w)", " ", out, flags=re.IGNORECASE)
    out = "".join(" " if c in SPECIAL_CHARS else c for c in out)
    words, seen = [], set()
    for w in out.split():
        key = w.lower().strip(",-")
        if _is_plain_word(key) and key in seen:
            continue  # drop repeated plain words; keep units like USB-C
        seen.add(key)
        core = w.strip(",.;:")
        if core.isupper() and len(core) > 2 and core not in ALLOWED_CAPS:
            w = w.replace(core, core.capitalize())
        words.append(w)
    out = " ".join(words)
    out = re.sub(r"\s*-\s*(-\s*)+", " - ", out)  # "- -" left after removing phrases
    return out.strip(" -,")[:MAX_TITLE_LEN]


def remove_claims(text: str) -> str:
    """Drop sentences that contain a banned claim."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    patterns = PESTICIDE_PATTERNS + HEALTH_PATTERNS + SHOP_TALK_PATTERNS
    return " ".join(s for s in sentences if not _has(patterns, s)).strip()
