"""One photo through every model stage, before a real sweep.

  .venv/Scripts/python tools/smoke_models.py shelf.jpg [wall.jpg]

Checks the key and model names work, prints what each stage returned, the latency and the
cost. Use a photo of a real shelf with a marker on it; nothing is cached.
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from pipeline import books as B, gemini, identify, items as IT, room, scale  # noqa: E402


def main(shelf: str, wall: str | None = None):
    cache = Path(tempfile.mkdtemp())
    img = cv2.imread(shelf)
    if img is None:
        raise SystemExit(f"cannot read {shelf}")
    ms = scale.detect_markers(img)
    print(f"markers: {[(m.id, m.kind, round(m.side_px)) for m in ms] or 'none - stick one on the shelf front'}")
    print(f"sharpness: {B.sharpness(img):.0f} (below ~60 on a 960 px copy reads as blurred)")

    t = time.monotonic()
    det = B.detect_spines(shelf, cache)
    print(f"\n[{gemini.VISION_MODEL}] spines: {len(det['books'])} in {time.monotonic() - t:.1f}s; "
          f"units {len(det.get('shelf_units', []))}; problems {det['capture_problems']}")
    for d in det["books"][:12]:
        print(f"  {d['legibility']:10} {d.get('orientation', ''):8} {d.get('spine_text', '')[:60]}")
    legible = [d for d in det["books"] if d["legibility"] != "unreadable"][:5]
    for d in legible:
        r = identify.identify(d, cache)
        print(f"  -> {r['status']:12} {r['title'][:50]} | {r['author']} ({r['id_confidence']})")

    t = time.monotonic()
    it = IT.detect_items(shelf, cache)
    print(f"\n[{gemini.VISION_MODEL}] items: {len(it['items'])} in {time.monotonic() - t:.1f}s")
    for d in it["items"][:10]:
        print(f"  {d['category']:12} {d['description'][:50]} | brand '{d.get('brand_model', '')}' | {d['mount']}")

    if wall:
        t = time.monotonic()
        c = room.point_corners(wall, cache)
        print(f"\n[{gemini.SPATIAL_MODEL}] corners in {time.monotonic() - t:.1f}s: "
              f"{[(p['label'], p['point'], p['visible']) for p in c['points']]}")

    s = gemini.ledger_summary()
    print(f"\ncost ${s['total_cost_usd']}  " + "  ".join(f"{k}: {v['calls']} call(s) {v['latency_s']:.1f}s"
                                                     for k, v in s["by_stage"].items()))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(*sys.argv[1:3])
