"""Stage: price a book in the policyholder's market.

Rule from the brief: no price may come from a model's memory. Every amount here is parsed
out of a retailer page that was fetched during this run, and the URL and fetch time travel
with it. A model is used only to *find* candidate pages in markets without an adapter
(grounded search); the price is then read from the page's own structured data, never from
the model's text.

Market adapters (locale is a setting, not code paths sprinkled around):
  IN  new:  Bookswagon (sale price)          used: Bookchor ("Good" grade)
  US  new:  AbeBooks lowest NEW listing      used: AbeBooks median used listing
  any other country: grounded search -> fetch -> schema.org Offer price, else convert
  from the nearest adapter market and label it converted (Frankfurter / ECB rates).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import html
import json
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
from rapidfuzz import fuzz
from pipeline.fsutil import atomic_write

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/131 Safari/537.36",
      "Accept-Language": "en-IN,en;q=0.9"}

CURRENCY = {"IN": "INR", "US": "USD", "GB": "GBP", "CA": "CAD", "AU": "AUD", "DE": "EUR",
            "FR": "EUR", "AE": "AED", "SG": "SGD"}
# Above these a book goes to human appraisal instead of being auto-priced.
APPRAISAL_THRESHOLD = {"INR": 5000, "USD": 75, "GBP": 60, "EUR": 70}
FALLBACK_MARKET = {"IN": "US", "US": "IN"}   # where to convert from when nothing local exists


@dataclass
class Page:
    url: str
    text: str
    retrieved_at: str


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def fetch(url: str, cache_dir: Path, params: dict | None = None) -> Page | None:
    key = hashlib.sha1((url + json.dumps(params or {}, sort_keys=True)).encode()).hexdigest()[:20]
    path = cache_dir / f"page_{key}.json"
    if path.exists():
        d = json.loads(path.read_text(encoding="utf-8"))
        return Page(d["url"], d["text"], d["retrieved_at"])
    for attempt in range(2):  # a slow retailer must not hold the packet past the 5-minute bar
        try:
            r = httpx.get(url, params=params, headers=UA, timeout=12, follow_redirects=True)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            page = Page(str(r.url), r.text, _now())
            atomic_write(path, json.dumps(page.__dict__), encoding="utf-8")
            return page
        except httpx.HTTPError:
            time.sleep(1)
    return None


SPECIAL = re.compile(r"\b(illustrated|deluxe|graphic|box(ed)? set|collector'?s|anniversary|signed|"
                     r"hindi|bengali|tamil|telugu|marathi|gujarati|malayalam|kannada|spanish|french|german|"
                     r"audio ?book|audio cd|summary|workbook|study guide|colouring|coloring)\b", re.I)


def _n(s: str) -> str:
    s = html.unescape(s or "").lower()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s)).strip()


def _main_title(s: str) -> str:
    # " - " too: Indian listings write "Ikigai - The Japanese Secret..." where a spine says "Ikigai".
    # Spaced dashes only, so "Catch-22" stays whole.
    t = re.split(r"[:(\[]|\s[-–—]\s", html.unescape(s or ""))[0].strip()
    return re.sub(r"^(the|a|an)\s+", "", t, flags=re.I)   # "Alchemist" == "The Alchemist"


def _title_ok(want: str, got: str, author: str = "", got_author: str = "", loose: bool = False) -> bool:
    """Same work, plain edition: main titles agree and the author agrees. Illustrated,
    translated and special editions are a different replacement product."""
    if SPECIAL.search(got) and not SPECIAL.search(want):
        return False
    a, b = _n(_main_title(want)), _n(_main_title(got))
    if re.findall(r"\d+", a) != re.findall(r"\d+", b):   # volume 1 is not volume 2
        return False
    score = fuzz.token_set_ratio(a, b) if loose else fuzz.token_sort_ratio(a, b)
    if score < 88:
        return False
    if author and got_author:
        # Indian editions often list the co-author first ("Arun Tiwari" for Wings of Fire),
        # so the author may appear in the listing's title instead
        return fuzz.token_set_ratio(_n(author), _n(got_author + " " + got)) >= 70
    return True


def _price(amount, currency, source, url, retrieved_at, **extra) -> dict:
    return {"amount": round(float(amount), 2), "currency": currency, "source": source,
            "url": url, "retrieved_at": retrieved_at, "converted": False, **extra}


def _isbns(*values) -> list[str]:
    seen, res = set(), []
    for i in values:
        i = re.sub(r"[^0-9X]", "", i or "")
        if len(i) in (10, 13) and i not in seen:
            seen.add(i); res.append(i)
    return res


# ---------------------------------------------------------------- India
# Replacement = cheapest new copy of the same work, plain English edition, by the same author.
# Open Library's ISBN list is mostly foreign editions, so retailers are searched by title
# and author, and the matched retail ISBN is then used for the used-copy lookup.

def _bookswagon_products(page: Page) -> list[dict]:
    t = page.text.replace('\\"', '"')
    out = []
    for chunk in t.split('"product_Title":')[1:]:
        g = lambda k: (re.search(r'"%s":"([^"]*)"' % k, chunk) or [None, ""])[1]
        title = chunk.split('",')[0].strip('" ')
        out.append({"title": title, "author": g("authorName1"), "mrp": g("product_ActualPrice"),
                    "sale": g("product_SalePrice"), "isbn13": g("iSBN13"), "binding": g("binding"),
                    "slug": g("product_TitleURl"), "availability": g("availability")})
    return [p for p in out if p["isbn13"] and float(p["sale"] or 0) > 0]


def bookswagon_new(ident: dict, cache_dir: Path) -> dict | None:
    title, author = ident["title"], ident.get("author", "")
    slug = re.sub(r"[^a-z0-9]+", "-", f"{_main_title(title)} {author.split(',')[0]}".lower()).strip("-")
    page = fetch(f"https://www.bookswagon.com/search-books/{slug}", cache_dir)
    cands = [p for p in (_bookswagon_products(page) if page else [])
             if _title_ok(title, p["title"], author, p["author"])]
    # Shop's own relevance order, in-stock first, paperback first: the copy a person buying a
    # replacement would actually get. Cheapest-first picked out-of-stock foreign reprints.
    rank = {"Available": 0, "International Edition": 1}
    cands = [p for p in cands if p["availability"] in rank]
    cands.sort(key=lambda p: (rank[p["availability"]], p["binding"] != "Paperback"))
    for best in cands[:3]:
        prod = fetch(f"https://www.bookswagon.com/book/{best['slug']}/{best['isbn13']}", cache_dir)
        if not prod:
            continue
        # verify on the product page itself: its schema.org price must equal the listed sale price
        on_page = re.findall(r'"price"\s*:\s*"?([\d.]+)', prod.text)
        if on_page and abs(float(on_page[0]) - float(best["sale"])) <= 1:
            return _price(on_page[0], "INR", "Bookswagon (new, sale price)", prod.url, prod.retrieved_at,
                          edition_isbn=best["isbn13"], binding=best["binding"], list_price=best["mrp"],
                          availability=best["availability"], search_url=page.url, matches_seen=len(cands))
    return None


def bookchor_used(ident: dict, cache_dir: Path, isbns: list[str], ceiling: float | None = None) -> dict | None:
    """Used copy of the same work, "Good" grade first. A listing dearer than the new price is
    a different, collectible edition (a ₹9,478 1997 first US printing of a ₹329 paperback),
    not evidence of what the shelf copy is worth, so the next edition is tried instead."""
    q = f"{_main_title(ident['title'])} {ident.get('author', '').split(',')[0]}".strip()
    search = fetch("https://www.bookchor.com/search/", cache_dir, {"query": q})
    if search:
        found = re.findall(r'href="https://www\.bookchor\.com/book/([0-9X]{10,13})/([^"]*)"', search.text)
        hits = [i for i, slug in dict.fromkeys(found) if _title_ok(ident["title"], slug.replace("-", " "), loose=True)]
        isbns = _isbns(*isbns[:1], *hits, *isbns[1:])
    for isbn in isbns[:2]:  # each try is a slow page; 5 tries per book missed the 5-minute bar
        page = fetch(f"https://www.bookchor.com/book/{isbn}/", cache_dir)
        if not page:
            continue
        m = re.search(r"<title>(.*?)</title>", page.text, re.S)
        got = re.sub(r"^Buy\s+|\s*\|\s*Bookchor.*$", "", (m.group(1) if m else "").strip())
        got_title, _, got_author = got.partition(" By ")
        if not _title_ok(ident["title"], got_title, ident.get("author", ""), got_author, loose=True):
            continue
        grades = dict(re.findall(r"<p>\s*([A-Za-z ]+?)\s*<span>\s*₹\s*([\d,]+)\s*</span>\s*</p>", page.text))
        for grade in ("Good", "Very Good", "Almost New", "Like New", "Fair"):
            if grade in grades:
                if ceiling and float(grades[grade].replace(",", "")) > ceiling:
                    break
                return _price(grades[grade].replace(",", ""), "INR", "Bookchor (used)", page.url,
                              page.retrieved_at, condition_assumed=f"{grade} (Bookchor grade)", edition_isbn=isbn)
    return None


# ---------------------------------------------------------------- US (AbeBooks)
ABE_NEW, ABE_USED = "100121501", "100121503"


def _abebooks(ident: dict, cond: str, cache_dir: Path, binding: str | None = "s") -> tuple[list[dict], Page | None]:
    # bi=s: softcover. A replacement for a shelf of paperbacks is a paperback; mixing in
    # hardbacks pushed the US "new" median 20-40 % high. Falls back to any binding.
    params = {"tn": _main_title(ident["title"]).strip(), "an": ident.get("author", "").split(",")[0],
              "sortby": "17", "n": cond}
    page = fetch("https://www.abebooks.com/servlet/SearchResults", cache_dir, {**params, "bi": binding} if binding else params)
    if binding and page and 'data-csa-c-cost' not in page.text:
        return _abebooks(ident, cond, cache_dir, None)
    if not page:
        return [], None
    rows = []
    for tag in re.findall(r"<button [^>]*data-csa-c-action=\"add-to-basket\"[^>]*>", page.text):
        a = dict(re.findall(r'(data-csa-c-[\w-]+|aria-label)="([^"]*)"', tag))
        label = html.unescape(a.get("aria-label", "")).replace("Add to basket: ", "")
        if "data-csa-c-cost" not in a or not _title_ok(ident["title"], label.split(":")[0] if ":" in label else label):
            continue
        rows.append({"id": a.get("data-csa-c-item-id"), "cond": a.get("data-csa-c-item-condition", ""),
                     "cur": a.get("data-csa-c-purchase-currency", ""), "cost": float(a["data-csa-c-cost"]),
                     "label": label})
    return rows, page


def abebooks_prices(ident: dict, cache_dir: Path) -> tuple[dict | None, dict | None]:
    rep = usd = None
    new, page = _abebooks(ident, ABE_NEW, cache_dir)
    new = [r for r in new if r["cond"] == "NEW"]
    if new:
        # median of the ten cheapest new copies: the single cheapest is often a remainder
        # or an Indian reprint shipped abroad, not what a US buyer pays at a shop
        cheapest = sorted(new, key=lambda r: r["cost"])[:10]
        rep = _price(statistics.median(r["cost"] for r in cheapest), new[0]["cur"],
                     f"AbeBooks (median of {len(cheapest)} cheapest new "
                     f"{'softcover ' if 'bi=s' in page.url else ''}listings, excl. shipping)", page.url,
                     page.retrieved_at, listings_used=[r["id"] for r in cheapest])
    used, page = _abebooks(ident, ABE_USED, cache_dir)
    used = [r for r in used if r["cond"].startswith("USED") and r["cond"] != "USED_POOR"]
    if used:
        med = statistics.median(r["cost"] for r in used)
        grades = sorted({r["cond"][5:].lower() for r in used})
        usd = _price(med, used[0]["cur"], "AbeBooks (median of cheapest used listings, excl. shipping)",
                     page.url, page.retrieved_at,
                     condition_assumed=f"Good (median of {len(used)} used copies graded {', '.join(grades)})",
                     listings_used=[r["id"] for r in used])
    return rep, usd


# ---------------------------------------------------------------- other markets

def grounded_offer(ident: dict, country: str, cache_dir: Path) -> dict | None:
    """A model finds candidate pages; the price is read from the page's schema.org Offer."""
    from . import gemini
    cur = CURRENCY.get(country, "")
    prompt = (f"Find online bookshop product pages in country code {country} selling a NEW copy of "
              f"'{ident['title']}' by {ident.get('author', '')}. List the product page URLs only.")
    try:
        _, sources = gemini.grounded_search("books.price_search", prompt)
    except Exception:
        return None
    for s in sources[:5]:
        page = fetch(s["url"], cache_dir)
        if not page or not _title_ok(ident["title"], page.text[:20000]):
            continue
        for amt, c in _schema_offers(page.text):
            if c == cur:
                return _price(amt, cur, f"{s['title'] or 'retailer'} (found by grounded search, price read from page)",
                              page.url, page.retrieved_at)
    return None


def _schema_offers(html: str) -> list[tuple[float, str]]:
    out = []
    for blob in re.findall(r'<script[^>]*application/ld\+json[^>]*>(.*?)</script>', html, re.S):
        for p, c in re.findall(r'"price"\s*:\s*"?([\d.]+)"?[^}]*?"priceCurrency"\s*:\s*"(\w{3})"', blob):
            out.append((float(p), c))
        for c, p in re.findall(r'"priceCurrency"\s*:\s*"(\w{3})"[^}]*?"price"\s*:\s*"?([\d.]+)', blob):
            out.append((float(p), c))
    for p in re.findall(r'property="(?:product|og):price:amount"\s+content="([\d.]+)"', html):
        c = re.search(r'property="(?:product|og):price:currency"\s+content="(\w{3})"', html)
        if c:
            out.append((float(p), c.group(1)))
    return out


# ---------------------------------------------------------------- FX

def fx_rate(src: str, dst: str, cache_dir: Path) -> tuple[float, str, str] | None:
    if src == dst:
        return 1.0, "", ""
    page = fetch("https://api.frankfurter.dev/v1/latest", cache_dir, {"from": src, "to": dst})
    if not page:
        return None
    d = json.loads(page.text)
    return float(d["rates"][dst]), page.url, d.get("date", "")


def convert(p: dict | None, dst: str, cache_dir: Path) -> dict | None:
    if not p or p["currency"] == dst:
        return p
    fx = fx_rate(p["currency"], dst, cache_dir)
    if not fx:
        return None
    rate, fx_url, fx_date = fx
    return {**p, "amount": round(p["amount"] * rate, 2), "currency": dst, "converted": True,
            "converted_from": {"amount": p["amount"], "currency": p["currency"], "rate": rate,
                               "rate_source": f"Frankfurter (ECB) {fx_date}", "rate_url": fx_url}}


# ---------------------------------------------------------------- entry point

def _market(country: str, ident: dict, cache_dir: Path) -> tuple[dict | None, dict | None]:
    if country == "IN":
        new = bookswagon_new(ident, cache_dir)
        isbns = _isbns((new or {}).get("edition_isbn"), ident.get("isbn"),
                       *[i for i in ident.get("isbn_candidates") or [] if i.startswith(("978", "0", "1"))])
        return new, bookchor_used(ident, cache_dir, isbns, ceiling=(new or {}).get("amount"))
    if country == "US":
        return abebooks_prices(ident, cache_dir)
    return grounded_offer(ident, country, cache_dir), None


def price_book(ident: dict, country: str, cache_dir: Path, flags: list[str] | None = None) -> dict:
    """Returns {replacement_cost, used_value, needs_appraisal, reasons}. Amounts are in the
    market currency; missing prices are None and must be excluded from totals."""
    cur = CURRENCY.get(country, "USD")
    flags = list(flags or [])
    rep, used = _market(country, ident, cache_dir)
    if not rep or not used:   # fill the gap from another market, labelled converted
        alt = FALLBACK_MARKET.get(country, "US")
        arep, aused = _market(alt, ident, cache_dir)
        rep = rep or convert(arep, cur, cache_dir)
        used = used or convert(aused, cur, cache_dir)
    if used and not used.get("condition_assumed"):
        used["condition_assumed"] = "Good"
    if rep and used and used["amount"] > rep["amount"]:
        # indemnity: a used copy is never worth more than buying the book new
        used = {**used, "amount": rep["amount"], "capped_at_replacement": True}
    reasons = []
    if rep is None:
        reasons.append("no new price found in any market")
    if used is None:
        reasons.append("no used price found in any market")
    limit = APPRAISAL_THRESHOLD.get(cur)
    top = max([p["amount"] for p in (rep, used) if p] or [0])
    if limit and top > limit:
        flags.append(f"price {top:.0f} {cur} above appraisal threshold {limit}")
    return {"replacement_cost": rep, "used_value": used, "needs_appraisal": bool(flags),
            "appraisal_reasons": flags, "missing": reasons, "currency": cur}


RARE_WORDS = re.compile(r"\b(signed|first edition|1st ed|limited edition|numbered|leather[- ]bound|"
                        r"antiquarian|inscribed|folio society)\b", re.I)


def rarity_flags(reading: dict, ident: dict, first_publish_year: int | None = None) -> list[str]:
    """Signals that a copy may be worth more than its edition: never auto-price these."""
    out = []
    text = " ".join(str(reading.get(k, "")) for k in ("spine_text", "notes", "publisher"))
    m = RARE_WORDS.search(text)
    if m:
        out.append(f"spine/notes mention '{m.group(0)}'")
    if ident.get("status") == "identified" and not ident.get("isbn_candidates") and (first_publish_year or 9999) < 1970:
        out.append(f"no ISBN edition and first published {first_publish_year}: possibly antiquarian")
    return out
