"""The scorer itself: synthetic packet + ground truth derived from the synthetic scene."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests")); sys.path.insert(0, str(ROOT / "eval"))

import score  # noqa: E402
import test_packet as TP  # noqa: E402


def test_scorer_on_synthetic():
    p, truth = TP.run()
    gt = ROOT / ".test_gt"; gt.mkdir(exist_ok=True)
    with (gt / "books.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["shelf", "position", "title", "author", "legible", "height_cm", "thickness_cm", "notes"])
        for k, b in enumerate(truth):
            legible = k % 4 == 0
            w.writerow(["shelf 1", k + 1, f"Book {k}" if legible else "", f"Author {k}" if legible else "",
                        "yes" if legible else "no", f"{b['h']:.1f}" if legible and k < 80 else "",
                        f"{b['t']:.1f}" if legible and k < 80 else "", ""])
    with (gt / "prices.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["title", "kind", "amount", "currency", "source", "url", "checked_on"])
        for k in (0, 4, 12, 16, 20):
            w.writerow([f"Book {k}", "new", 300 + k, "INR", "stub", "", ""])
            w.writerow([f"Book {k}", "used", 150 + k, "INR", "stub", "", ""])
    (gt / "items.csv").write_text("item,category,w_cm,h_cm,d_cm,brand_model,notes\nframed portrait,portrait,,,,,\n", encoding="utf-8")
    (gt / "room.json").write_text(json.dumps({"true_book_count": len(truth), "length_m": None, "width_m": None}), encoding="utf-8")
    res, perr = score.score(p, gt)
    for r in res:
        print(r)
    got = {m: ok for m, _, _, ok in res}
    assert got["Book count"] and got["Titles correct (legible spines)"] and got["Confidently wrong"]
    assert got["Spine dimensions (h and t)"] and got["Book prices"] and got["Non-book items found"]


if __name__ == "__main__":
    test_scorer_on_synthetic(); print("ok")
