"""Bookchor used-price selection against canned pages (no network)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import pricing  # noqa: E402

SEARCH = ('<a href="https://www.bookchor.com/book/9780679308508/the-god-of-small-things">x</a>'
          '<a href="https://www.bookchor.com/book/9780143028574/god-of-small-things">y</a>')


def book(grade, amount):
    return (f"<title>Buy The God of Small Things By Arundhati Roy | Bookchor</title>"
            f"<p>{grade} <span>₹ {amount}</span></p>")


PAGES = {"https://www.bookchor.com/search/": SEARCH,
         "https://www.bookchor.com/book/9780679308508/": book("Almost New", "9,478"),   # collectible
         "https://www.bookchor.com/book/9780143028574/": book("Good", "180")}


def fake_fetch(url, cache_dir, params=None):
    return pricing.Page(url, PAGES[url], "2026-12-06T00:00:00+00:00") if url in PAGES else None


IDENT = {"status": "identified", "title": "The God of Small Things", "author": "Arundhati Roy"}


def test_collectible_listing_above_new_is_skipped(monkeypatch):
    monkeypatch.setattr(pricing, "fetch", fake_fetch)
    u = pricing.bookchor_used(IDENT, Path("."), [], ceiling=329)
    assert u["amount"] == 180 and u["url"].endswith("9780143028574/") and "Good" in u["condition_assumed"]


def test_without_a_new_price_the_first_match_stands(monkeypatch):
    monkeypatch.setattr(pricing, "fetch", fake_fetch)
    assert pricing.bookchor_used(IDENT, Path("."), [])["amount"] == 9478


def test_subtitle_after_a_dash_is_the_same_work():
    ok = pricing._title_ok
    assert ok("Ikigai", "Ikigai - The Japanese Secret to a Long and Happy Life", "Hector Garcia", "Hector Garcia, J. Ramalingam")
    assert not ok("Ikigai", "Ikigai for Teens", "Hector Garcia", "Francesc Miralles")
    assert not ok("Sapiens", "Sapiens - A Graphic History", "Yuval Noah Harari", "Yuval Noah Harari")
    assert ok("Catch-22", "Catch-22") and not ok("Catch-22", "Catch-23")
