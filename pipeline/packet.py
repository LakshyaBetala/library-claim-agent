"""Assemble claim_packet.json (the output contract) and report.html from pipeline results.

Totals are sums over the lines in this file, never a model's output. Anything not
confidently known stays empty and gets a review_queue line saying why.
"""
from __future__ import annotations

import datetime as dt
import html
import json
import re
from pathlib import Path

from .items import item_dimensions

ID_CONFIDENCE_REVIEW = 0.9


def _money(p: dict | None, used: bool = False) -> dict:
    if not p:
        base = {"amount": None, "source": "", "url": "", "retrieved_at": ""}
        return {**base, "condition_assumed": ""} if used else {**base, "converted": False}
    out = {"amount": p["amount"], "currency": p["currency"], "source": p["source"], "url": p["url"],
           "retrieved_at": p["retrieved_at"]}
    if used:
        out["condition_assumed"] = p.get("condition_assumed", "")
        out["converted"] = p.get("converted", False)
    else:
        out["converted"] = p.get("converted", False)
    for k in ("converted_from", "edition_isbn", "capped_at_replacement", "list_price", "availability",
              "search_url", "listings_used", "listing_id"):
        if p.get(k) not in (None, "", []):
            out[k] = p[k]
    return out


def _rows(books, chains):
    """shelf label + left-to-right position from each book's place in its chain's anchor frame."""
    labels = {}
    for ci, chain in enumerate(chains):
        mine = [b for b in books if b.chain_idx == ci]
        if not mine:
            continue
        hs = [b.anchor_box[3] - b.anchor_box[1] for b in mine]
        gap = 0.5 * sorted(hs)[len(hs) // 2]
        mine.sort(key=lambda b: (b.anchor_box[1] + b.anchor_box[3]) / 2)
        row, last = 1, None
        rows: dict[int, list] = {}
        for b in mine:
            cy = (b.anchor_box[1] + b.anchor_box[3]) / 2
            if last is not None and cy - last > gap:
                row += 1
            rows.setdefault(row, []).append(b); last = cy
        unit = f"unit {chain.by_kind['shelf']}" if "shelf" in chain.by_kind else f"pan {ci + 1}"
        for r, bs in rows.items():
            for pos, b in enumerate(sorted(bs, key=lambda b: b.anchor_box[0]), 1):
                labels[id(b)] = (f"{unit} / shelf {r}", pos)
    return labels


def build(*, session, frames, chains, books, results, excluded_chains, items, item_prices,
          room_info, room_review, shelved_m2, shelf_run, units, spines, second, ledger, elapsed_s) -> dict:
    from .books import spine_dimensions
    country, cur = session.get("country", "IN"), None
    review: list[dict] = []
    excl_idx = {chains.index(c) for c in excluded_chains}
    labels = _rows(books, chains)

    out_books = []
    for n, (book, (ident, price)) in enumerate(zip(books, results), 1):
        bid = f"B{n:03d}"
        best = book.best()
        shelf, pos = labels.get(id(book), ("", 0))
        h, t = spine_dimensions(book)
        if book.chain_idx in excl_idx:
            review.append({"ref_id": bid, "reason": "excluded by policyholder (not theirs); not counted"})
            continue
        status = ident["status"]
        if price and price["needs_appraisal"]:
            status = "needs_appraisal"
        line = {
            "id": bid, "shelf": shelf, "position": pos, "frame_ref": f"frames/{best.frame_ref}",
            "frame_refs": sorted({f"frames/{o.frame_ref}" for o in book.obs}),
            "status": status, "title": ident["title"], "author": ident["author"],
            "edition": ident["edition"], "isbn": ident["isbn"],
            "spine_height_cm": h, "spine_thickness_cm": t, "id_confidence": ident["id_confidence"],
            "replacement_cost": _money(price and not price["needs_appraisal"] and price["replacement_cost"]),
            "used_value": _money(price and not price["needs_appraisal"] and price["used_value"], used=True),
            "spine_text_read": best.det.get("spine_text", ""), "orientation": best.det.get("orientation", ""),
            "id_evidence": ident["evidence"], "views": len(book.obs),
            "crop_ref": f"crops/{bid}.jpg", "_crop": (str(Path(frames[best.frame_idx].path)), best.box_px),
        }
        if price:
            cur = price["currency"]
        out_books.append(line)
        # review lines
        if ident["status"] == "unidentified":
            review.append({"ref_id": bid, "reason": f"unidentified: {ident['evidence']}"})
        elif ident["id_confidence"] < ID_CONFIDENCE_REVIEW:
            review.append({"ref_id": bid, "reason": ident.get("review_reason")
                            or f"identification confidence {ident['id_confidence']}"})
        if h is None:
            review.append({"ref_id": bid, "reason": "no metric scale for this shelf (no shelf marker in view) "
                                                    "or spine cut off in every view: dimensions blank"})
        if price:
            for r in price["appraisal_reasons"]:
                review.append({"ref_id": bid, "reason": f"needs appraisal: {r}; excluded from totals"})
            for m in price["missing"]:
                review.append({"ref_id": bid, "reason": f"{m}; excluded from that total"})
            for k in ("replacement_cost", "used_value"):
                p = price[k]
                if p and p.get("converted") and not price["needs_appraisal"]:
                    review.append({"ref_id": bid, "reason": f"{k} converted from {p['converted_from']['currency']} "
                                                            f"(no local listing found)"})
                n = len((p or {}).get("listings_used") or [])
                if p and 0 < n < 5 and not price["needs_appraisal"]:
                    review.append({"ref_id": bid, "reason": f"{k} is a median of only {n} listing{'s' * (n > 1)}"})
            u = price["used_value"]
            if u and u.get("capped_at_replacement") and not price["needs_appraisal"]:
                review.append({"ref_id": bid, "reason": "used price found was dearer than new; used value "
                                                        "capped at replacement, check the edition"})

    out_items = []
    for n, (it, pr) in enumerate(zip(items, item_prices), 1):
        iid = f"I{n:03d}"
        d = it.det
        if it.chain_idx in excl_idx:
            continue
        rc = pr["replacement_cost"]
        dims = item_dimensions(it)
        out_items.append({
            "id": iid, "category": d["category"], "description": d["description"],
            "brand_model": d.get("brand_model", ""), "frame_ref": f"frames/{max(it.obs, key=lambda o: o['anchor_box'][2] - o['anchor_box'][0])['frame_ref']}",
            "dimensions_cm": dims, "status": pr["status"],
            "replacement_cost": {k: rc.get(k) for k in ("low", "high", "source", "url", "retrieved_at")}
                                | {"currency": rc.get("currency"), "basis": rc.get("basis", ""),
                                   "all_sources": rc.get("all_sources", [])},
            "confidence": round(0.9 if d.get("brand_model") else 0.6 if pr["status"] == "range" else 0.5, 2),
            "material": d.get("material", ""), "brand_evidence": d.get("brand_evidence", ""),
            "mount": d.get("mount", ""), "views": len(it.obs),
            "crop_ref": f"crops/{iid}.jpg", "_crop": _item_crop(it, frames),
        })
        if pr.get("reason"):
            review.append({"ref_id": iid, "reason": pr["reason"]})
        if dims["w"] is None:
            review.append({"ref_id": iid, "reason": "not on a marked plane (free-standing): dimensions not measured"})
        cur = cur or rc.get("currency")

    for r in room_review:
        review.append({"ref_id": "room", "reason": r})
    problems = sorted({p for d in spines.values() for p in d.get("capture_problems", [])})
    for p in problems[:15]:
        review.append({"ref_id": "capture", "reason": p})

    priced = [b for b in out_books if b["status"] != "needs_appraisal"]
    rep_sum = sum(b["replacement_cost"]["amount"] or 0 for b in priced)
    used_sum = sum(b["used_value"]["amount"] or 0 for b in priced)
    excl_books = [b for b in out_books if b["status"] == "needs_appraisal"
                  or (b["status"] == "identified" and b["replacement_cost"]["amount"] is None)]
    excl_items = [i for i in out_items if i["replacement_cost"]["low"] is None]
    lo = sum(i["replacement_cost"]["low"] or 0 for i in out_items)
    hi = sum(i["replacement_cost"]["high"] or 0 for i in out_items)

    sec_country, sec_rows = second
    second_out = [{"id": next((x["id"] for x in out_books if x["title"] == i["title"]), ""),
                   "title": i["title"], "country": sec_country,
                   "replacement_cost": _money(not p["needs_appraisal"] and p["replacement_cost"]),
                   "used_value": _money(not p["needs_appraisal"] and p["used_value"], used=True),
                   "needs_appraisal": p["needs_appraisal"]} for _, i, p in sec_rows]

    return {
        "sweep": {"id": session.get("id", ""), "captured_at": session.get("captured_at", ""),
                  "device": session.get("device", ""), "duration_s": session.get("duration_s", 0),
                  "country": country, "currency": cur or session.get("currency", "")},
        "room": {**{k: room_info.get(k) for k in ("length_m", "width_m", "height_m", "floor_area_m2", "wall_area_m2")},
                 "shelved_wall_area_m2": shelved_m2,
                 "floor_area_ft2": room_info.get("floor_area_ft2"), "wall_area_ft2": room_info.get("wall_area_ft2"),
                 "shelved_wall_area_ft2": None if shelved_m2 is None else round(shelved_m2 * 10.7639, 1),
                 "scale_method": "printed ArUco markers of known size (shelf IDs 0-19, wall IDs 20-39); planar "
                                 "homography per surface, propagated along registered frame chains",
                 "shape": room_info.get("shape"), "walls_measured": room_info.get("walls_measured"),
                 "shelving_units": units,
                 "confidence": _room_conf(room_info, room_review)},
        "books": out_books,
        "items": out_items,
        "totals": {
            "book_count": len(out_books),
            "books_identified": sum(b["status"] != "unidentified" for b in out_books),
            "books_unidentified": sum(b["status"] == "unidentified" for b in out_books),
            "shelf_run_m": shelf_run,
            "books_replacement_cost": round(rep_sum, 2), "books_used_value": round(used_sum, 2),
            "items_replacement_cost_low": round(lo, 2), "items_replacement_cost_high": round(hi, 2),
            "excluded_from_totals": len(excl_books) + len(excl_items),
            "currency": cur,
        },
        "review_queue": review,
        "second_country_pricing": second_out,
        "corrections_applied": session.get("corrections", []),
        "run": {"finished_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
                "pipeline_s": elapsed_s, "keyframes": len(frames), "chains": len(chains),
                "cost_usd": ledger["total_cost_usd"], "stages": ledger["by_stage"]},
    }


def _item_crop(it, frames):
    o = max(it.obs, key=lambda o: (not o["det"].get("edge_cut"), o["anchor_box"][2] - o["anchor_box"][0]))
    return str(Path(frames[o["frame_idx"]].path)), o["box_px"]


def _write_crops(p: dict, sweep: Path) -> None:
    import cv2
    (sweep / "crops").mkdir(exist_ok=True)
    cache: dict[str, object] = {}
    for line in p["books"] + p["items"]:
        spec = line.pop("_crop", None)
        if not spec:
            continue
        path, (x0, y0, x1, y1) = spec
        img = cache.setdefault(path, cv2.imread(path))
        if img is None:
            line["crop_ref"] = ""
            continue
        h, w = img.shape[:2]
        pad = 0.15 * max(x1 - x0, y1 - y0)
        crop = img[max(0, int(y0 - pad)):min(h, int(y1 + pad)), max(0, int(x0 - pad)):min(w, int(x1 + pad))]
        if crop.size == 0:
            line["crop_ref"] = ""
            continue
        s = 320 / max(crop.shape[:2])
        if s < 1:
            crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(sweep / line["crop_ref"]), crop, [cv2.IMWRITE_JPEG_QUALITY, 85])


def _room_conf(info, review) -> float:
    have = sum(info.get(k) is not None for k in ("length_m", "width_m", "height_m"))
    return round(max(0.0, have / 3 - 0.15 * len(review)), 2)


def write(p: dict, sweep: Path) -> None:
    from .audit import audit
    _write_crops(p, sweep)
    p["audit"] = audit(p, sweep)   # after the crops and frames exist, so frame_refs are checked for real
    (sweep / "claim_packet.json").write_text(json.dumps(p, indent=1, ensure_ascii=False), encoding="utf-8")
    (sweep / "report.html").write_text(render_html(p), encoding="utf-8")


def _e(v) -> str:
    return "" if v is None else html.escape(str(v))


def _amt(m: dict | None) -> str:
    if not m or m.get("amount") is None:
        return "<span class=na>not priced</span>"
    conv = " <small>(converted)</small>" if m.get("converted") else ""
    return (f"<a href='{_e(m['url'])}'>{m['amount']:,.0f} {_e(m.get('currency', ''))}</a>{conv}"
            f"<br><small>{_e(m['source'])}, {_e(m['retrieved_at'][:10])}"
            f"{', ' + _e(m['condition_assumed']) if m.get('condition_assumed') else ''}</small>")


def _thumb(line: dict) -> str:
    return (f"<img src='{_e(line['crop_ref'])}' alt='{_e(line['id'])} evidence' loading=lazy>"
            if line.get("crop_ref") else "frame")


def render_html(p: dict) -> str:
    t, r, s = p["totals"], p["room"], p["sweep"]
    cur = t.get("currency") or ""
    book_rows = "".join(
        f"<tr class='{b['status']}'><td>{b['id']}</td><td>{_e(b['shelf'])} #{b['position']}</td>"
        f"<td><b>{_e(b['title']) or '<i>unidentified</i>'}</b><br><small>{_e(b['author'])} "
        f"{_e(b['edition'])}</small>{'<br><small class=read>spine: ' + _e(b['spine_text_read']) + '</small>' if b['spine_text_read'] else ''}</td>"
        f"<td>{_e(b['status'])}<br><small>conf {b['id_confidence']}</small></td>"
        f"<td>{_e(b['spine_height_cm'])} × {_e(b['spine_thickness_cm'])}</td>"
        f"<td>{_amt(b['replacement_cost'])}</td><td>{_amt(b['used_value'])}</td>"
        f"<td><a href='{_e(b['frame_ref'])}'>{_thumb(b)}</a></td></tr>" for b in p["books"])
    item_rows = "".join(
        f"<tr class='{i['status']}'><td>{i['id']}</td><td>{_e(i['category'])}</td>"
        f"<td>{_e(i['description'])}<br><small>{_e(i['brand_model'])} {_e(i['material'])}</small></td>"
        f"<td>{_e(i['dimensions_cm']['w'])} × {_e(i['dimensions_cm']['h'])}</td><td>{_e(i['status'])}</td>"
        f"<td>{'' if i['replacement_cost']['low'] is None else f'''<a href='{_e(i['replacement_cost']['url'])}'>{i['replacement_cost']['low']:,.0f}–{i['replacement_cost']['high']:,.0f}</a><br><small>{_e(i['replacement_cost']['source'])[:140]}</small>'''}</td>"
        f"<td><a href='{_e(i['frame_ref'])}'>{_thumb(i)}</a></td></tr>" for i in p["items"])
    # grouped by reason so 60 unreadable spines read as one line an adjuster can act on
    groups: dict[str, list[str]] = {}
    for q in p["review_queue"]:
        groups.setdefault(re.sub(r"\d+(\.\d+)?", "#", q["reason"]) if q["ref_id"].startswith(("B", "I")) else q["reason"], []).append(q["ref_id"])
    review_rows = "".join(f"<li><b>{len(ids)}×</b> {_e(r)} <small>{_e(', '.join(ids[:40]))}{' …' if len(ids) > 40 else ''}</small></li>"
                          for r, ids in sorted(groups.items(), key=lambda kv: -len(kv[1])))
    second_rows = "".join(f"<tr><td>{_e(x['id'])}</td><td>{_e(x['title'])}</td>" + (
        "<td colspan=2>needs appraisal in this market too</td></tr>" if x["needs_appraisal"] else
        f"<td>{_amt(x['replacement_cost'])}</td><td>{_amt(x['used_value'])}</td></tr>") for x in p["second_country_pricing"])
    f = lambda v, u="": "—" if v is None else f"{v}{u}"
    return f"""<!doctype html><html lang=en><meta charset=utf-8><title>Claim packet {_e(s['id'])}</title>
<style>body{{font:14px/1.45 system-ui,sans-serif;max-width:1200px;margin:24px auto;padding:0 16px;color:#111}}
table{{border-collapse:collapse;width:100%;margin:8px 0 24px}}td,th{{border-bottom:1px solid #ddd;padding:6px;text-align:left;vertical-align:top}}
small{{color:#555}}.na{{color:#a00}}tr.unidentified td{{background:#fafafa}}tr.needs_appraisal td{{background:#fff6e5}}
.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}.card{{border:1px solid #ddd;padding:10px;border-radius:6px}}
.card b{{display:block;font-size:20px}}td img{{max-height:110px;max-width:160px;border-radius:3px}}small.read{{font-family:monospace}}</style>
<h1>Contents claim packet</h1>
<p>Sweep {_e(s['id'])} · {_e(s['captured_at'])} · {_e(s['device'])} · {s['duration_s']} s · {_e(s['country'])} / {_e(s['currency'])}</p>
<div class=grid>
<div class=card>Books counted<b>{t['book_count']}</b><small>{t['books_identified']} identified, {t['books_unidentified']} unidentified</small></div>
<div class=card>Books replacement<b>{t['books_replacement_cost']:,.0f} {cur}</b><small>used value {t['books_used_value']:,.0f} {cur}</small></div>
<div class=card>Other contents<b>{f"{t['items_replacement_cost_low']:,.0f}–{t['items_replacement_cost_high']:,.0f} {cur}" if t['items_replacement_cost_high'] else 'none priced'}</b><small>{t['excluded_from_totals']} line{'' if t['excluded_from_totals'] == 1 else 's'} excluded from totals</small></div>
<div class=card>Shelf run<b>{f(t['shelf_run_m'], ' m')}</b><small>shelved wall {f(r['shelved_wall_area_m2'], ' m²')}</small></div>
</div>
<h2>Room</h2>
<p>{f(r['length_m'], ' m')} × {f(r['width_m'], ' m')}, ceiling {f(r['height_m'], ' m')}; shape: {_e(r['shape'])}.
Floor {f(r['floor_area_m2'], ' m²')} ({f(r['floor_area_ft2'], ' ft²')}); walls gross {f(r['wall_area_m2'], ' m²')} ({f(r['wall_area_ft2'], ' ft²')});
shelving covers {f(r['shelved_wall_area_m2'], ' m²')} ({f(r['shelved_wall_area_ft2'], ' ft²')}). Confidence {r['confidence']}.<br>
<small>Scale: {_e(r['scale_method'])}</small></p>
<h2>Review queue ({len(p['review_queue'])})</h2><ul>{review_rows}</ul>
<h2>Books</h2><table><tr><th>ID</th><th>Shelf</th><th>Title</th><th>Status</th><th>Spine cm (h × t)</th><th>Replacement</th><th>Used</th><th>Evidence</th></tr>{book_rows}</table>
<h2>Other contents</h2><table><tr><th>ID</th><th>Category</th><th>Description</th><th>W × H cm</th><th>Status</th><th>Replacement ({cur})</th><th>Evidence</th></tr>{item_rows}</table>
<h2>Same books priced in a second country ({_e(p['second_country_pricing'][0]['country'] if p['second_country_pricing'] else '')})</h2>
<table><tr><th>ID</th><th>Title</th><th>Replacement</th><th>Used</th></tr>{second_rows}</table>
<p><b>Independent audit:</b> {p['audit']['checks']} checks against the brief's rules, {len(p['audit']['disagreements'])} disagreements.
{''.join(f"<br><span class=na>{_e(x['ref_id'])}: {_e(x['disagreement'])}</span>" for x in p['audit']['disagreements'][:30])}</p>
<p><small>Totals are computed from the lines above. Pipeline {p['run']['pipeline_s']} s, model cost ${p['run']['cost_usd']}. Every price links to the page it was read from.</small></p>
</html>"""
