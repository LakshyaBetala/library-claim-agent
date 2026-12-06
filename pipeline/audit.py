"""Independent audit of a claim packet against the brief's rules.

  .venv/Scripts/python -m pipeline.audit sweeps/<id>

Reads only the packet dict and the files beside it. It shares no code with packet.py, so
a bug in how the packet adds up or links evidence shows up here as a disagreement rather
than being repeated. Exit code 1 if anything disagrees.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

CONTRACT = {
    "sweep": ("id", "captured_at", "device", "duration_s", "country", "currency"),
    "room": ("length_m", "width_m", "height_m", "floor_area_m2", "wall_area_m2", "shelved_wall_area_m2",
             "scale_method", "confidence"),
    "book": ("id", "shelf", "position", "frame_ref", "status", "title", "author", "edition", "isbn",
             "spine_height_cm", "spine_thickness_cm", "id_confidence", "replacement_cost", "used_value"),
    "item": ("id", "category", "description", "brand_model", "frame_ref", "dimensions_cm", "status",
             "replacement_cost", "confidence"),
    "totals": ("book_count", "books_identified", "books_unidentified", "shelf_run_m", "books_replacement_cost",
               "books_used_value", "items_replacement_cost_low", "items_replacement_cost_high",
               "excluded_from_totals"),
}
ART = {"art", "portrait", "painting", "framed art"}


def audit(p: dict, sweep: Path) -> dict:
    bad: list[dict] = []
    checks = 0

    def check(ok: bool, ref: str, msg: str):
        nonlocal checks
        checks += 1
        if not ok:
            bad.append({"ref_id": ref, "disagreement": msg})

    for sec in ("sweep", "room", "totals"):
        for k in CONTRACT[sec]:
            check(k in p.get(sec, {}), sec, f"contract field {sec}.{k} missing")
    cur = p.get("sweep", {}).get("currency")
    ids = {"room", "capture"}

    for b in p.get("books", []):
        ref = b.get("id", "?")
        ids.add(ref)
        for k in CONTRACT["book"]:
            check(k in b, ref, f"contract field {k} missing")
        check(bool(b.get("frame_ref")) and (sweep / b["frame_ref"]).is_file(), ref, f"frame_ref {b.get('frame_ref')!r} does not open")
        rc, uv = b.get("replacement_cost") or {}, b.get("used_value") or {}
        if b.get("status") == "unidentified":
            # brief: log it with dimensions, do not guess a title
            check(not b.get("title") and not b.get("author"), ref, "unidentified book carries a title or author")
            check(rc.get("amount") is None and uv.get("amount") is None, ref, "unidentified book carries a price")
        for name, m in (("replacement_cost", rc), ("used_value", uv)):
            if m.get("amount") is None:
                continue
            check(bool(m.get("source")) and str(m.get("url", "")).startswith("http") and bool(m.get("retrieved_at")),
                  ref, f"{name} has no source, url or retrieval date")
            check(m.get("currency") in (None, cur) or bool(m.get("converted")), ref,
                  f"{name} in {m.get('currency')} without the converted label")
        if uv.get("amount") is not None:
            check(bool(uv.get("condition_assumed")), ref, "used value has no assumed condition")
        if rc.get("amount") is not None and uv.get("amount") is not None:
            check(uv["amount"] <= rc["amount"] + 0.01, ref, f"used {uv['amount']} above replacement {rc['amount']}")

    corrections = " ".join(c.get("kind", "") for c in p.get("corrections_applied", []))
    for it in p.get("items", []):
        ref = it.get("id", "?")
        ids.add(ref)
        for k in CONTRACT["item"]:
            check(k in it, ref, f"contract field {k} missing")
        check(bool(it.get("frame_ref")) and (sweep / it["frame_ref"]).is_file(), ref, f"frame_ref {it.get('frame_ref')!r} does not open")
        rc = it.get("replacement_cost") or {}
        if rc.get("low") is not None:
            check(rc.get("high") is not None and rc["low"] <= rc["high"], ref, "price range low above high")
            check(str(rc.get("url", "")).startswith("http") and bool(rc.get("retrieved_at")), ref, "item price has no url or date")
        if it.get("category", "").lower() in ART and "item_is_print" not in corrections:
            check(it.get("status") == "needs_appraisal" and rc.get("low") is None, ref,
                  "art priced without the policyholder saying it is a print")

    books, items, t = p.get("books", []), p.get("items", []), p.get("totals", {})
    counted = [b for b in books if b.get("status") != "needs_appraisal"]
    amt = lambda b, k: (b.get(k) or {}).get("amount") or 0
    expect = {
        "book_count": len(books),
        "books_identified": sum(b.get("status") != "unidentified" for b in books),
        "books_unidentified": sum(b.get("status") == "unidentified" for b in books),
        "books_replacement_cost": round(sum(amt(b, "replacement_cost") for b in counted), 2),
        "books_used_value": round(sum(amt(b, "used_value") for b in counted), 2),
        "items_replacement_cost_low": round(sum((i["replacement_cost"].get("low") or 0) for i in items), 2),
        "items_replacement_cost_high": round(sum((i["replacement_cost"].get("high") or 0) for i in items), 2),
    }
    for k, v in expect.items():
        check(abs((t.get(k) or 0) - v) < 0.01, "totals", f"{k} is {t.get(k)}, lines add up to {v}")
    for b in books:
        if b.get("status") == "needs_appraisal":
            check(amt(b, "replacement_cost") == 0, b["id"], "needs_appraisal book carries an amount (it would look counted)")

    home_appraisal = {b["id"] for b in books if b.get("status") == "needs_appraisal"}
    for x in p.get("second_country_pricing", []):
        check(x.get("id") not in home_appraisal, x.get("id", "?"), "appraisal book used as a second-country example")
        if x.get("needs_appraisal"):
            check(amt(x, "replacement_cost") == 0 and amt(x, "used_value") == 0, x.get("id", "?"),
                  "second-country line needs appraisal but carries a price")

    queued = {q.get("ref_id") for q in p.get("review_queue", [])}
    for q in p.get("review_queue", []):
        check(q.get("ref_id") in ids, q.get("ref_id", "?"), "review line points at no book, item or room")
        check(bool(q.get("reason")), q.get("ref_id", "?"), "review line has no reason")
    for line in books + items:
        unsure = (line.get("status") in ("unidentified", "needs_appraisal")
                  or (line in books and line.get("status") == "identified" and amt(line, "replacement_cost") == 0)
                  or (line in items and (line.get("replacement_cost") or {}).get("low") is None))
        if unsure:
            check(line["id"] in queued, line["id"], f"{line.get('status')} line is not in the review queue")
    return {"checks": checks, "disagreements": bad}


def main(sweep: str) -> int:
    d = Path(sweep)
    r = audit(json.loads((d / "claim_packet.json").read_text(encoding="utf-8")), d)
    for x in r["disagreements"]:
        print(f"  {x['ref_id']:8} {x['disagreement']}")
    print(f"{r['checks']} checks, {len(r['disagreements'])} disagreements")
    return 1 if r["disagreements"] else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    sys.exit(main(sys.argv[1]))
