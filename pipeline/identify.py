"""Stage: resolve a spine reading to a work (and an edition when the spine supports it).

Open Library is the catalogue: free, no key, returns ISBNs and publishers. A match is
accepted only when the title read off the spine agrees with the catalogue title (and the
author, when one was read). Anything weaker stays unidentified: the brief penalises a
confidently wrong title harder than a blank one.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import time

import httpx
from rapidfuzz import fuzz
from pipeline.fsutil import atomic_write

OL = "https://openlibrary.org"
UA = {"User-Agent": "library-claim-agent/0.1 (take-home assignment)"}
TITLE_MIN = 88


class CatalogueUnavailable(RuntimeError):
    pass
AUTHOR_MIN = 75


def _norm(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _cached_get(url: str, params: dict, cache_dir: Path) -> dict:
    key = re.sub(r"[^\w]+", "_", url + json.dumps(params, sort_keys=True))[-150:]
    path = cache_dir / f"ol_{key}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    last = None
    for attempt in range(3):
        try:
            r = httpx.get(url, params=params, headers=UA, timeout=30, follow_redirects=True)
            r.raise_for_status()
            data = r.json()
            break
        except (httpx.HTTPError, ValueError) as exc:
            last = exc
            time.sleep(2 * (attempt + 1))
    else:
        raise CatalogueUnavailable(str(last))
    atomic_write(path, json.dumps(data), encoding="utf-8")
    return data


def identify(reading: dict, cache_dir: Path) -> dict:
    """reading: {title, author, publisher, spine_text, legibility}. Returns identification dict."""
    title = (reading.get("title") or "").strip()
    author = (reading.get("author") or "").strip()
    publisher = (reading.get("publisher") or "").strip()
    spine = (reading.get("spine_text") or "").strip()
    out = {"status": "unidentified", "title": "", "author": "", "edition": "", "isbn": "",
           "work_key": "", "id_confidence": 0.0, "evidence": "", "candidates_checked": 0}
    if reading.get("legibility") == "unreadable" or not (title or spine):
        out["evidence"] = "spine not legible"
        return out

    params = {"fields": "key,title,subtitle,alternative_title,author_name,first_publish_year,isbn,publisher,edition_count",
              "limit": 8}
    # Two query styles, merged: free-text q ranks canonical works first, fielded title/author
    # catches works the free-text index misses. Open Library has gaps either way.
    queries = []
    if title:
        queries.append({**params, "q": f"{title} {author}".strip()})
        queries.append({**params, "title": title, **({"author": author} if author else {})})
    else:
        queries.append({**params, "q": spine})
    docs, seen = [], set()
    try:
        for q in queries:
            for d in _cached_get(f"{OL}/search.json", q, cache_dir).get("docs", []):
                if d["key"] not in seen:
                    seen.add(d["key"]); docs.append(d)
        if not docs and author and title:   # author misread is common; retry on title alone
            docs = _cached_get(f"{OL}/search.json", {**params, "title": title}, cache_dir).get("docs", [])
    except CatalogueUnavailable as exc:
        out["evidence"] = f"catalogue unavailable: {exc}"
        out["review_reason"] = "catalogue lookup failed; retry"
        return out
    out["candidates_checked"] = len(docs)

    probe_title = _norm(title or spine)
    best, best_score = None, 0.0
    for d in docs:
        main = _norm(d.get("title", ""))
        full = _norm(d.get("title", "") + " " + (d.get("subtitle") or ""))
        # translated works are often filed under the original title ("O Alquimista")
        alts = [_norm(a) for a in (d.get("alternative_title") or [])[:40]]
        if title and reading.get("legibility") == "clear":
            # token_sort penalises extra words: "The Alchemist" must not match "The Alchemist Graphic Novel"
            t_score = max([fuzz.token_sort_ratio(probe_title, x) for x in [main, full] + alts])
        elif title:
            # partly legible: the visible words must be a near-exact run inside the catalogue title
            t_score = fuzz.partial_ratio(probe_title, main) if len(probe_title) >= 8 else 0
        else:
            t_score = fuzz.partial_ratio(main, probe_title) if len(main) >= 6 else 0
        if title and re.findall(r"\d+", probe_title) and not any(
                re.findall(r"\d+", probe_title) == re.findall(r"\d+", x) for x in [main, full] + alts):
            continue   # a number on the spine (volume, year, edition) must appear in the catalogue title
        authors = d.get("author_name") or []
        a_score = max((fuzz.token_set_ratio(_norm(author or spine), _norm(a)) for a in authors), default=0)
        if author and a_score < AUTHOR_MIN:
            continue
        if not author and not title and a_score < AUTHOR_MIN:
            continue   # spine-text-only match needs the author on the spine too
        # popularity breaks ties between same-title works
        score = t_score + min(d.get("edition_count", 0), 200) / 20
        if t_score >= TITLE_MIN and score > best_score:
            best, best_score = d, score
    if not best:
        out["evidence"] = f"no catalogue match above {TITLE_MIN} for '{title or spine}'"
        return out

    shown = best["title"]
    if fuzz.token_sort_ratio(probe_title, _norm(shown)) < TITLE_MIN:
        shown = next((a for a in best.get("alternative_title") or []
                      if fuzz.token_sort_ratio(probe_title, _norm(a)) >= TITLE_MIN), shown)
    out.update(status="identified", title=shown, author=", ".join(re.sub(r"\s*\(.*?\)", "", a) for a in (best.get("author_name") or [])[:2]),
               work_key=best["key"],
               evidence=f"Open Library {OL}{best['key']} matched spine title '{title or spine}'")
    t_only = best_score - min(best.get("edition_count", 0), 200) / 20
    legible = 1.0 if reading.get("legibility") == "clear" and title else 0.6
    out["id_confidence"] = round(legible * min(1.0, t_only / 100), 2)

    # A spine shows the publisher at most, never the printing, so no ISBN is claimed for the
    # copy on the shelf. Pricing matches an equivalent in-print edition and reports its ISBN.
    if publisher:
        out["edition"] = publisher
        out["evidence"] += f"; publisher '{publisher}' read from spine (printing not determinable)"
    out["isbn_candidates"] = (best.get("isbn") or [])[:10]   # for price lookup, not reported as the edition
    return out


def view_consensus(readings: list[dict], used: str = "") -> dict:
    """Titles read from every legible view of one book. A model that invents a plausible title
    from a blurred spine rarely invents the same one twice, so a view that reads a clearly
    different title is evidence against the identification."""
    ts = [t for t in (_norm(r.get("title") or "") for r in readings
                      if r.get("legibility") in ("clear", "partial")) if len(t) >= 4]
    if len(ts) < 2:
        return {"views": len(ts), "agree": len(ts), "dissent": ""}
    support = lambda t: sum(fuzz.token_sort_ratio(t, u) >= 85 for u in ts)
    anchor = _norm(used) if len(_norm(used)) >= 4 else max(ts, key=support)   # the reading identification used
    # partial_ratio: a cut view reading "the alchemist" vs "alchemist" is not a dissent
    dissent = next((u for u in ts if fuzz.partial_ratio(anchor, u) < 60), "")
    return {"views": len(ts), "agree": support(anchor), "dissent": dissent}


def apply_consensus(ident: dict, cons: dict) -> dict:
    if ident["status"] != "identified" or not cons["dissent"]:
        return ident
    return {**ident, "id_confidence": round(ident["id_confidence"] * 0.7, 2),
            "evidence": ident["evidence"] + f"; {cons['views'] - cons['agree']} of {cons['views']} views read "
                                            f"a different title ('{cons['dissent']}')",
            "review_reason": f"views disagree on the title: one view read '{cons['dissent']}'"}
