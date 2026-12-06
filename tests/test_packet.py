"""End-to-end run of pipeline.sweep on synthetic frames with every model and network call
stubbed. Checks the output contract, that totals equal the sum of the lines, that voice
corrections land on the right object, and the wall/room measurement against known truth.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import test_geometry as G  # noqa: E402
from pipeline import books as B, identify, items as IT, pricing, room, scale, sweep  # noqa: E402

WALL_W_CM, WALL_H_CM = 380.0, 270.0     # the synthetic wall's true size
WPX = 3                                  # px per cm for the wall scene


def wall_scene(seed=1):
    rng = np.random.default_rng(seed)
    h, w = int((WALL_H_CM + 40) * WPX), int((WALL_W_CM + 80) * WPX)
    img = rng.integers(150, 200, (h, w, 3)).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 2)
    for _ in range(900):   # wall texture: posters, switches, paint blotches
        x, y = int(rng.uniform(0, w)), int(rng.uniform(0, h))
        cv2.circle(img, (x, y), int(rng.integers(3, 12)), tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
    x0, y0 = 40 * WPX, 20 * WPX            # wall's top-left corner in scene px
    cv2.rectangle(img, (x0, y0), (x0 + int(WALL_W_CM * WPX), y0 + int(WALL_H_CM * WPX)), (40, 40, 40), 2)
    m = cv2.aruco.generateImageMarker(scale.ARUCO_DICT, 20, int(15 * WPX))
    pad = np.full((int(15 * WPX) + 20,) * 2, 255, np.uint8); pad[10:-10, 10:-10] = m
    mx, my = x0 + int(150 * WPX), y0 + int(120 * WPX)
    img[my:my + pad.shape[0], mx:mx + pad.shape[1]] = cv2.cvtColor(pad, cv2.COLOR_GRAY2BGR)
    corners = {"ceiling_left": (x0, y0), "ceiling_right": (x0 + WALL_W_CM * WPX, y0),
               "floor_left": (x0, y0 + WALL_H_CM * WPX), "floor_right": (x0 + WALL_W_CM * WPX, y0 + WALL_H_CM * WPX)}
    return img, corners


def film_wall(scene, out_dir: Path, start_ms: int, n=6):
    hs = []
    H_s, W_s = scene.shape[:2]
    half = H_s * G.FRAME[0] / G.FRAME[1] / 2
    for i in range(n):
        cx = half + i * (W_s - 2 * half) / (n - 1)
        src = np.float32([[cx - half, 0], [cx + half, 0], [cx + half, H_s], [cx - half, H_s]])
        dst = np.float32([[10, 15], [G.FRAME[0] - 10, 0], [G.FRAME[0], G.FRAME[1]], [0, G.FRAME[1] - 10]])
        H = cv2.getPerspectiveTransform(src, dst)
        cv2.imwrite(str(out_dir / f"f_{start_ms + i * 700:07d}.jpg"), cv2.warpPerspective(scene, H, G.FRAME))
        hs.append(H)
    return hs


def run():
    tmp = ROOT / ".test_packet"
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "frames").mkdir(parents=True)
    scene, truth = G.make_scene()
    Hs = G.film(scene, tmp / "frames")
    wscene, corners = wall_scene()
    wall_start = 60_000
    WHs = film_wall(wscene, tmp / "frames", wall_start)

    shelf_detect = G.fake_detect(truth, Hs)
    # give every 4th book a legible title so identification/pricing paths run
    def detect_spines(path, cache_dir):
        ms = int(Path(path).stem.split("_")[1])
        if ms >= wall_start:
            return {"books": [], "shelf_units": [], "capture_problems": []}
        d = shelf_detect(path, cache_dir)
        H = Hs[ms // 700]
        for b in d["books"]:
            x = (b["box_2d"][1] + b["box_2d"][3]) / 2000 * G.FRAME[0]
            sx = cv2.perspectiveTransform(np.float32([[[x, 400]]]), np.linalg.inv(H))[0, 0, 0] / G.PX_PER_CM
            k = min(range(len(truth)), key=lambda i: abs((truth[i]["x0"] + truth[i]["x1"]) / 2 - sx))
            if k % 4 == 0:
                b.update(spine_text=f"Book {k} Author {k}", title=f"Book {k}", author=f"Author {k}", legibility="clear")
        # box only the part of the unit that is in frame, as a detector would
        gx, gy = np.meshgrid(np.linspace(15, 395, 200), np.linspace(40, 72, 20))
        pts = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32) * G.PX_PER_CM
        q = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H).reshape(-1, 2)
        q = q[(q[:, 0] >= 0) & (q[:, 0] < 1280) & (q[:, 1] >= 0) & (q[:, 1] < 720)]
        d["shelf_units"] = [{"box_2d": [int(q[:, 1].min() / 720 * 1000), int(q[:, 0].min() / 1280 * 1000),
                                        int(q[:, 1].max() / 720 * 1000), int(q[:, 0].max() / 1280 * 1000)],
                             "edge_cut": True}] if len(q) else []
        return d

    def detect_items(path, cache_dir):
        ms = int(Path(path).stem.split("_")[1])
        if ms >= wall_start:
            return {"items": [{"box_2d": [100, 100, 300, 300], "category": "portrait", "description": "framed portrait",
                               "mount": "on_wall", "edge_cut": False}]}
        return {"items": []}

    def point_corners(path, cache_dir):
        ms = int(Path(path).stem.split("_")[1])
        H = WHs[(ms - wall_start) // 700]
        pts = []
        for label, (x, y) in corners.items():
            q = cv2.perspectiveTransform(np.float32([[[x, y]]]), H)[0, 0]
            vis = 0 <= q[0] < G.FRAME[0] and 0 <= q[1] < G.FRAME[1]
            pts.append({"label": label, "point": [int(q[1] / 720 * 1000), int(q[0] / 1280 * 1000)], "visible": bool(vis)})
        return {"points": pts}

    def fake_identify(reading, cache_dir):
        if reading.get("legibility") != "clear":
            return {"status": "unidentified", "title": "", "author": "", "edition": "", "isbn": "", "work_key": "",
                    "id_confidence": 0.0, "evidence": "spine not legible", "candidates_checked": 0}
        return {"status": "identified", "title": reading["title"], "author": reading["author"], "edition": "",
                "isbn": "", "work_key": "/works/X", "id_confidence": 1.0, "evidence": "stub", "isbn_candidates": []}

    def fake_price(ident, country, cache_dir, flags=None):
        cur = pricing.CURRENCY[country]
        k = int(ident["title"].split()[-1])
        mk = lambda a, src: {"amount": float(a), "currency": cur, "source": src, "url": f"https://x/{k}",
                             "retrieved_at": "2026-12-06T00:00:00+00:00", "converted": False}
        flags = list(flags or [])
        if k == 8:
            flags.append("price above appraisal threshold")
        thin = {"listings_used": ["a", "b"]} if k == 12 else {}
        return {"replacement_cost": {**mk(300 + k, "stub new"), **thin}, "used_value": {**mk(150 + k, "stub used"), "condition_assumed": "Good"},
                "needs_appraisal": bool(flags), "appraisal_reasons": flags, "missing": [], "currency": cur}

    def fake_price_item(det, country, cache_dir, is_print=False):
        cur = pricing.CURRENCY[country]
        if not is_print:
            return {"status": "needs_appraisal", "replacement_cost": {"low": None, "high": None, "source": "", "url": "",
                                                                      "retrieved_at": "", "currency": cur}, "reason": "art"}
        return {"status": "range", "reason": "", "replacement_cost": {
            "low": 800.0, "high": 1500.0, "currency": cur, "source": "stub print shop", "url": "https://x/print",
            "retrieved_at": "2026-12-06T00:00:00+00:00"}}

    orig = (B.detect_spines, IT.detect_items, room.point_corners, identify.identify, pricing.price_book, IT.price_item)
    B.detect_spines, IT.detect_items, room.point_corners = detect_spines, detect_items, point_corners
    identify.identify, pricing.price_book, IT.price_item = fake_identify, fake_price, fake_price_item
    try:
        session = {"id": "synthetic", "captured_at": "2026-12-06T10:00:00+05:30", "device": "test", "duration_s": 70,
                   "country": "IN", "currency": "INR",
                   "corrections": [{"t_s": 61.0, "kind": "item_is_print", "text": "that is a print"}]}
        (tmp / "session.json").write_text(json.dumps(session))
        out = sweep.run(tmp, log=lambda *_: None)
    finally:
        B.detect_spines, IT.detect_items, room.point_corners, identify.identify, pricing.price_book, IT.price_item = orig
    return out, truth


def test_packet_contract_and_room():
    p, truth = run()
    for k in ("sweep", "room", "books", "items", "totals", "review_queue"):
        assert k in p
    for k in ("length_m", "width_m", "height_m", "floor_area_m2", "wall_area_m2", "shelved_wall_area_m2", "scale_method", "confidence"):
        assert k in p["room"], k
    b0 = p["books"][0]
    for k in ("id", "shelf", "position", "frame_ref", "status", "title", "author", "edition", "isbn", "spine_height_cm",
              "spine_thickness_cm", "id_confidence", "replacement_cost", "used_value"):
        assert k in b0, k
    t = p["totals"]
    priced = [b for b in p["books"] if b["status"] != "needs_appraisal"]
    assert abs(t["books_replacement_cost"] - sum(b["replacement_cost"]["amount"] or 0 for b in priced)) < 0.01
    assert t["book_count"] == len(p["books"]) and abs(t["book_count"] - len(truth)) / len(truth) <= 0.05
    assert any(b["status"] == "needs_appraisal" for b in p["books"]), "appraisal flag lost"
    assert all(Path(ROOT / ".test_packet" / b["frame_ref"]).exists() for b in p["books"])
    b12 = next(b["id"] for b in p["books"] if b["title"] == "Book 12")
    assert any(q["ref_id"] == b12 and "median of only 2 listings" in q["reason"] for q in p["review_queue"])
    # the spoken "that is a print" reached the portrait, so it was priced as a print and counted
    it = p["items"][0]
    assert it["status"] == "range" and (t["items_replacement_cost_low"], t["items_replacement_cost_high"]) == (800, 1500), it
    wall = next(w for w in p["room"]["walls_measured"] if w["marker_id"] == 20)
    print(f"wall {wall['width_cm']} x {wall['height_cm']} cm vs true {WALL_W_CM} x {WALL_H_CM}; "
          f"books {t['book_count']}/{len(truth)}; shelved {p['room']['shelved_wall_area_m2']} m2; review {len(p['review_queue'])}")
    assert abs(wall["width_cm"] - WALL_W_CM) / WALL_W_CM < 0.03
    assert abs(wall["height_cm"] - WALL_H_CM) / WALL_H_CM < 0.03
    assert abs(p["room"]["shelved_wall_area_m2"] - 3.8 * 0.32) / (3.8 * 0.32) < 0.1
    assert (ROOT / ".test_packet" / "report.html").exists()
    return p


if __name__ == "__main__":
    test_packet_contract_and_room()
    print("ok")


def test_audit_catches_planted_defects():
    """The auditor passes the real packet and catches each defect class planted in a copy."""
    import copy
    from pipeline.audit import audit
    d = ROOT / ".test_packet"
    if not (d / "claim_packet.json").exists():
        run()
    p = json.loads((d / "claim_packet.json").read_text(encoding="utf-8"))
    assert audit(p, d)["disagreements"] == [] and p["audit"]["disagreements"] == []

    ided = next(b for b in p["books"] if b["status"] == "identified" and b["replacement_cost"]["amount"])
    unid = next(b for b in p["books"] if b["status"] == "unidentified")
    plants = {
        "totals": lambda q: q["totals"].update(books_replacement_cost=q["totals"]["books_replacement_cost"] + 500),
        "guessed title": lambda q: _line(q, unid["id"]).update(title="The Alchemist"),
        "no source": lambda q: _line(q, ided["id"])["replacement_cost"].update(url=""),
        "missing frame": lambda q: _line(q, ided["id"]).update(frame_ref="frames/nope.jpg"),
        "used above new": lambda q: _line(q, ided["id"])["used_value"].update(amount=99999),
        "foreign currency": lambda q: _line(q, ided["id"])["replacement_cost"].update(currency="USD"),
        "art priced": lambda q: (q.update(corrections_applied=[]),),
        "appraisal priced abroad": lambda q: q["second_country_pricing"][0].update(
            id=next(b["id"] for b in q["books"] if b["status"] == "needs_appraisal")),
        "dropped review": lambda q: q.update(review_queue=[r for r in q["review_queue"] if r["ref_id"] != unid["id"]]),
    }
    for name, plant in plants.items():
        q = copy.deepcopy(p)
        plant(q)
        found = audit(q, d)["disagreements"]
        assert found, f"auditor missed: {name}"
    print("auditor caught", len(plants), "planted defects")


def _line(p, ref):
    return next(x for x in p["books"] + p["items"] if x["id"] == ref)
