"""Score a sweep's claim_packet.json against hand-collected ground truth, bar by bar.

  .venv/Scripts/python eval/score.py sweeps/<id> [--gt ground_truth]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

from rapidfuzz import fuzz


def norm(s: str) -> str:
    s = re.sub(r"[^\w\s]", " ", (s or "").lower())
    return re.sub(r"^(the|a|an)\s+", "", re.sub(r"\s+", " ", s).strip())


def same_title(a: str, b: str) -> bool:
    # numbers must agree exactly: "Book 4" is not "Book 44", volume 1 is not volume 2
    return (bool(a and b) and re.findall(r"\d+", a) == re.findall(r"\d+", b)
            and fuzz.token_sort_ratio(norm(a), norm(b)) >= 85)


def rows(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open(encoding="utf-8"))) if path.exists() else []


def pct(a, b):
    return None if a is None or not b else abs(a - b) / b


def score(packet: dict, gt: Path) -> list[tuple[str, str, str, bool | None]]:
    books, room_gt = rows(gt / "books.csv"), json.loads((gt / "room.json").read_text(encoding="utf-8"))
    out = []
    pb = packet["books"]

    true_n = room_gt.get("true_book_count") or len(books) or None
    e = pct(packet["totals"]["book_count"], true_n)
    out.append(("Book count", f"{packet['totals']['book_count']} vs {true_n}" + (f" ({e:.1%})" if e is not None else ""),
                "within 5 %", None if e is None else e <= 0.05))

    legible = [b for b in books if b["legible"].strip().lower().startswith("y")]
    ident = [b for b in pb if b["status"] != "unidentified" and b["title"]]
    hit = sum(any(same_title(g["title"], b["title"]) for b in ident) for g in legible)
    wrong = [b for b in ident if b["id_confidence"] >= 0.8 and not any(same_title(g["title"], b["title"]) for g in books)]
    acc = hit / len(legible) if legible else None
    cw = len(wrong) / len(pb) if pb else None
    out.append(("Titles correct (legible spines)", f"{hit}/{len(legible)}" + (f" ({acc:.0%})" if acc is not None else ""),
                "≥ 70 %", None if acc is None else acc >= 0.70))
    out.append(("Confidently wrong", f"{len(wrong)}/{len(pb)}" + (f" ({cw:.1%})" if cw is not None else "")
                + ("; " + "; ".join(b["title"] for b in wrong[:5]) if wrong else ""), "≤ 3 %", None if cw is None else cw <= 0.03))

    measured = [g for g in books if g.get("height_cm")]
    errs = []
    for g in measured:
        b = next((b for b in ident if same_title(g["title"], b["title"])), None)
        if b is None:
            b = next((b for b in pb if b["shelf"].endswith(g["shelf"]) and str(b["position"]) == g["position"]), None)
        if b and b["spine_height_cm"]:
            errs.append(max(pct(b["spine_height_cm"], float(g["height_cm"])),
                            pct(b["spine_thickness_cm"], float(g["thickness_cm"])) if g.get("thickness_cm") else 0))
    within = sum(x <= 0.15 for x in errs)
    out.append(("Spine dimensions (h and t)", f"{within}/{len(errs)} within 15 % (of {len(measured)} measured; "
                f"unmatched {len(measured) - len(errs)})", "within 15 %",
                None if not errs else within / len(errs) >= 0.8))

    price_rows = rows(gt / "prices.csv")
    perr = []
    for g in price_rows:
        b = next((b for b in pb if same_title(g["title"], b["title"])), None)
        key = "replacement_cost" if g["kind"].strip().lower() == "new" else "used_value"
        if b and b[key]["amount"]:
            perr.append((g["title"], g["kind"], b[key]["amount"], float(g["amount"]), pct(b[key]["amount"], float(g["amount"]))))
    ok = sum(x[4] <= 0.25 for x in perr)
    out.append(("Book prices", f"{ok}/{len(perr)} within 25 % (of {len(price_rows)} hand-checked)", "within 25 %",
                None if not perr else ok / len(perr) >= 0.8))

    items = rows(gt / "items.csv")
    found = 0
    for g in items:
        if any(fuzz.partial_ratio(norm(g["item"]), norm(i["description"] + " " + i["category"])) >= 80
               or norm(g["category"]) == norm(i["category"]) and fuzz.token_set_ratio(norm(g["item"]), norm(i["description"])) >= 60
               for i in packet["items"]):
            found += 1
    out.append(("Non-book items found", f"{found}/{len(items)}", "≥ 80 %", None if not items else found / len(items) >= 0.8))

    r = packet["room"]
    if room_gt.get("length_m") and room_gt.get("width_m"):
        fa = room_gt["length_m"] * room_gt["width_m"]
        e = pct(r["floor_area_m2"], fa)
        out.append(("Floor area", f"{r['floor_area_m2']} vs {fa:.2f} m²" + (f" ({e:.1%})" if e is not None else ""),
                    "within 10 %", None if e is None else e <= 0.10))
        if room_gt.get("height_m"):
            wa = 2 * (room_gt["length_m"] + room_gt["width_m"]) * room_gt["height_m"]
            e = pct(r["wall_area_m2"], wa)
            out.append(("Wall area (gross)", f"{r['wall_area_m2']} vs {wa:.2f} m²" + (f" ({e:.1%})" if e is not None else ""),
                        "within 15 %", None if e is None else e <= 0.15))
    s = packet["run"]["pipeline_s"]
    out.append(("Packet time after sweep", f"{s:.0f} s", "< 5 min", s < 300))
    return out, perr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep")
    ap.add_argument("--gt", default=str(Path(__file__).resolve().parents[1] / "ground_truth"))
    a = ap.parse_args()
    sweep = Path(a.sweep)
    packet = json.loads((sweep / "claim_packet.json").read_text(encoding="utf-8"))
    res, perr = score(packet, Path(a.gt))
    mark = {True: "PASS", False: "FAIL", None: "no ground truth"}
    md = ["| Measure | Result | Bar | |", "|---|---|---|---|"]
    md += [f"| {m} | {r} | {b} | {mark[p]} |" for m, r, b, p in res]
    if perr:
        md += ["", "| Price check | kind | packet | hand | error |", "|---|---|---|---|---|"]
        md += [f"| {t} | {k} | {a:,.0f} | {h:,.0f} | {e:.0%} |" for t, k, a, h, e in perr]
    text = "\n".join(md)
    (sweep / "results.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
