"""Stage: room dimensions, surface areas, shelving and shelf run, all from the sweep.

Scale: each wall carries a printed marker (IDs 20-39). The wall is a plane, so the marker's
homography maps any point on that wall to centimetres. The spatial model is asked only to
*point* at the wall's corner lines (where it meets the floor, the ceiling and the
neighbouring walls); the distances between those points are computed on the metric plane.
A pan along a wall is one registered chain, so the left corner can be seen in one frame and
the right corner in another and still be measured in the same coordinate system.

Rooms are reported as rectangles: length from walls 20/22, width from 21/23 (markers are
placed clockwise). If opposite walls disagree by more than 10 %, the room is flagged as not
rectangular and the mean is used, with both figures shown.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np

from . import gemini, scale
from pipeline.fsutil import atomic_write

SQFT = 10.7639

CORNER_SCHEMA = {
    "type": "object",
    "properties": {"points": {"type": "array", "items": {"type": "object", "properties": {
        "label": {"type": "string", "enum": ["floor_left", "floor_right", "ceiling_left", "ceiling_right"]},
        "point": {"type": "array", "items": {"type": "integer"}, "description": "[y, x] 0-1000"},
        "visible": {"type": "boolean"},
    }, "required": ["label", "point", "visible"]}}},
    "required": ["points"],
}

CORNER_PROMPT = """This photo shows a room wall with a printed black-and-white square marker on it.
Consider only the wall the marker is attached to. Point to where that wall's corners are:
- floor_left / floor_right: where the left / right end of this wall meets the floor
  (the bottom of the vertical corner line it shares with the neighbouring wall)
- ceiling_left / ceiling_right: the top of those corner lines, where they meet the ceiling.
visible=false when that corner is outside the photo or hidden behind furniture; in that
case still return a point but it will be ignored. Do not point at furniture edges, door
frames or window frames.
"""


def point_corners(frame_path: str | Path, cache_dir: Path) -> dict:
    cache = cache_dir / f"corners_{Path(frame_path).stem}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    out = gemini.generate_json("room.corners", gemini.SPATIAL_MODEL,
                               [gemini.image_part(frame_path), CORNER_PROMPT], CORNER_SCHEMA)
    atomic_write(cache, json.dumps(out, indent=1), encoding="utf-8")
    return out


def measure_wall(chain, frames, cache_dir: Path, max_frames: int = 8) -> dict:
    """Width and height (cm) of the wall a chain's marker is on, with the frames used."""
    step = max(1, len(chain.frames) // max_frames)
    pts: dict[str, list] = {}
    used: dict[str, list] = {}
    for fi in chain.frames[::step]:
        P = chain.to_plane(fi, "wall")
        if P is None:
            continue
        h, w = frames[fi].img_shape[:2]
        for p in point_corners(frames[fi].path, cache_dir).get("points", []):
            if not p.get("visible") or len(p.get("point", [])) != 2:
                continue
            y, x = p["point"]
            cm = scale.apply(P, [(x / 1000 * w, y / 1000 * h)])[0]
            pts.setdefault(p["label"], []).append(cm)
            used.setdefault(p["label"], []).append(Path(frames[fi].path).name)
    med = {k: np.median(np.array(v), axis=0) for k, v in pts.items()}
    dist = lambda a, b: float(np.linalg.norm(med[a] - med[b])) if a in med and b in med else None
    widths = [d for d in (dist("floor_left", "floor_right"), dist("ceiling_left", "ceiling_right")) if d]
    heights = [d for d in (dist("floor_left", "ceiling_left"), dist("floor_right", "ceiling_right")) if d]
    spread = {k: float(np.std(np.array(v), axis=0).max()) for k, v in pts.items() if len(v) > 1}
    return {"marker_id": chain.by_kind.get("wall"), "width_cm": round(max(widths), 1) if widths else None,
            "height_cm": round(statistics.median(heights), 1) if heights else None,
            "corner_frames": used, "corner_spread_cm": spread}


def room_summary(walls: list[dict]) -> tuple[dict, list[str]]:
    review: list[str] = []
    by_id = {w["marker_id"]: w for w in walls if w.get("width_cm")}
    def pair(a, b):
        vals = [by_id[i]["width_cm"] for i in (a, b) if i in by_id]
        if len(vals) == 2 and abs(vals[0] - vals[1]) / max(vals) > 0.10:
            review.append(f"walls {a} and {b} differ ({vals[0]:.0f} vs {vals[1]:.0f} cm): room may not be "
                          f"rectangular; mean used")
        return statistics.mean(vals) / 100 if vals else None
    length, width = pair(20, 22), pair(21, 23)
    heights = [w["height_cm"] for w in walls if w.get("height_cm")]
    height = statistics.median(heights) / 100 if heights else None
    room = {"length_m": _r(length), "width_m": _r(width), "height_m": _r(height),
            "floor_area_m2": None, "wall_area_m2": None, "floor_area_ft2": None, "wall_area_ft2": None,
            "shape": "rectangle (opposite walls averaged)", "walls_measured": walls}
    if length and width:
        room["floor_area_m2"] = _r(length * width)
        room["floor_area_ft2"] = _r(length * width * SQFT, 1)
    else:
        review.append("fewer than two adjacent walls measured: floor area not computed")
    if length and width and height:
        # gross wall area; openings (doors, windows) are not subtracted
        room["wall_area_m2"] = _r(2 * (length + width) * height)
        room["wall_area_ft2"] = _r(2 * (length + width) * height * SQFT, 1)
    elif not height:
        review.append("no floor-to-ceiling corner pair seen on a marked wall: height not measured")
    return room, review


def shelving(shelf_chains, frames, detections) -> tuple[float, float, list[dict]]:
    """(shelved wall area m2, shelf run m, per-unit detail) from shelf-unit boxes and spines
    measured on each shelf chain's plane."""
    from .books import to_px
    total_area, run, units = 0.0, 0.0, []
    for chain in shelf_chains:
        xs, heights, spines = [], [], []
        for fi in chain.frames:
            P = chain.to_plane(fi, "shelf")
            det = detections.get(fi)
            if P is None or not det:
                continue
            for u in det.get("shelf_units", []):
                if len(u.get("box_2d", [])) == 4:
                    x0, y0, x1, y1 = to_px(u["box_2d"], frames[fi].img_shape)
                    ym, xm = (y0 + y1) / 2, (x0 + x1) / 2
                    # mid-lines, not corners: an axis-aligned box in a tilted view is loose at its corners
                    l, r, t, b = scale.apply(P, [(x0, ym), (x1, ym), (xm, y0), (xm, y1)])
                    xs += [l[0], r[0]]
                    if not u.get("cut_top_or_bottom"):
                        heights.append(float(np.linalg.norm(b - t)))
            for b in det.get("books", []):
                if len(b.get("box_2d", [])) == 4 and not b.get("edge_cut"):
                    x0, y0, x1, y1 = to_px(b["box_2d"], frames[fi].img_shape)
                    q = scale.apply(P, [(x0, y0), (x1, y1)])
                    spines.append((min(q[:, 0]), max(q[:, 0]), (q[0, 1] + q[1, 1]) / 2))
        area = 0.0
        if xs and heights:
            area = float((max(xs) - min(xs)) * statistics.median(heights)) / 1e4
        unit_run = _shelf_run_cm(spines) / 100
        total_area += area
        run += unit_run
        units.append({"marker_id": chain.marker_id, "area_m2": _r(area), "shelf_run_m": _r(unit_run),
                      "frames": len(chain.frames)})
    return _r(total_area), _r(run), units


def _shelf_run_cm(spines: list[tuple[float, float, float]], row_gap_cm: float = 12.0,
                  bridge_cm: float = 2.0) -> float:
    """Group spine intervals into shelf rows by vertical centre, then sum the union of the
    horizontal intervals per row (overlapping views of the same book count once)."""
    if not spines:
        return 0.0
    spines = sorted(spines, key=lambda s: s[2])
    rows, cur = [], [spines[0]]
    for s in spines[1:]:
        if s[2] - cur[-1][2] > row_gap_cm:
            rows.append(cur); cur = []
        cur.append(s)
    rows.append(cur)
    total = 0.0
    for row in rows:
        iv = sorted((a, b) for a, b, _ in row)
        lo, hi = iv[0]
        for a, b in iv[1:]:
            if a > hi + bridge_cm:     # a real gap on the shelf; slivers between books are bridged
                total += hi - lo; lo, hi = a, b
            else:
                hi = max(hi, b)
        total += hi - lo
    return total


def _r(v, n=2):
    return None if v is None else round(float(v), n)
