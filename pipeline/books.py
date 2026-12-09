"""Stage: books from the spine.

1. detect_spines(frame)  - one model call per selected keyframe; returns boxes + verbatim text.
2. merge_books(chains)   - map every detection into its chain's anchor frame, cluster
                           duplicates, keep the best reading, measure on the metric plane.

The model is only asked to read what is printed. It is told not to infer a title from cover
design, colour or position, and an unreadable spine stays unidentified with its dimensions.
"""
from __future__ import annotations

import json
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from rapidfuzz import fuzz

from . import gemini, registration, scale
from pipeline.fsutil import atomic_write

SPINE_SCHEMA = {
    "type": "object",
    "properties": {
        "books": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "box_2d": {"type": "array", "items": {"type": "integer"},
                               "description": "[ymin, xmin, ymax, xmax] normalised 0-1000"},
                    "orientation": {"type": "string", "enum": ["upright", "flat", "leaning"]},
                    "spine_text": {"type": "string", "description": "every word printed on the spine, verbatim, in reading order"},
                    "title": {"type": "string"},
                    "author": {"type": "string"},
                    "publisher": {"type": "string"},
                    "legibility": {"type": "string", "enum": ["clear", "partial", "unreadable"]},
                    "edge_cut": {"type": "boolean", "description": "true if the spine is cut off by the image border"},
                    "notes": {"type": "string"},
                },
                "required": ["box_2d", "orientation", "spine_text", "legibility", "edge_cut"],
            },
        },
        "shelf_units": {"type": "array", "items": {"type": "object", "properties": {
            "box_2d": {"type": "array", "items": {"type": "integer"}},
            "edge_cut": {"type": "boolean"}}, "required": ["box_2d", "edge_cut"]},
            "description": "outer frame of each bookshelf / shelving unit visible"},
        "capture_problems": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["books", "shelf_units", "capture_problems"],
}

SPINE_PROMPT = """You are reading book spines in one photo of a home bookshelf for an insurance inventory.

Return one entry per physical book whose spine is visible, including books lying flat in stacks
(each book in a stack is its own entry) and books leaning at an angle.

Rules:
- box_2d tightly encloses that one spine, [ymin, xmin, ymax, xmax] on a 0-1000 scale.
- spine_text: copy exactly the words printed on the spine, nothing else. Leave it empty if you cannot read it.
- title / author / publisher: fill only from words you can actually read on this spine.
  Never infer a title from colour, cover design, series look, or neighbouring books. Empty is correct when unsure.
- legibility: clear = you can read the title; partial = some words; unreadable = none.
- edge_cut = true when the spine is cut off by the image border.
- Do not list objects that are not books (boxes, magazines in holders count only if they have a spine).
- shelf_units: the outer frame of each bookshelf or shelving unit in view (whole unit, not one shelf).
- capture_problems: short notes such as "motion blur on right half", "glare across top shelf",
  "bottom shelf not in frame", "spines too small to read, move closer". Empty list if the photo is fine.
"""


def detect_spines(frame_path: str | Path, cache_dir: Path) -> dict:
    cache = cache_dir / f"spines_{Path(frame_path).stem}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    out = gemini.generate_json("books.detect", gemini.VISION_MODEL,
                               [gemini.image_part(frame_path), SPINE_PROMPT], SPINE_SCHEMA)
    atomic_write(cache, json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def to_px(box_2d, shape) -> tuple[float, float, float, float]:
    h, w = shape[:2]
    y0, x0, y1, x1 = box_2d
    return x0 / 1000 * w, y0 / 1000 * h, x1 / 1000 * w, y1 / 1000 * h


@dataclass
class Observation:
    frame_idx: int
    frame_ref: str
    box_px: tuple
    anchor_box: tuple
    det: dict
    dims_cm: tuple | None = None  # (width, height) of the box on the metric plane


@dataclass
class Book:
    chain_idx: int
    obs: list[Observation] = field(default_factory=list)
    refined_thickness_cm: float | None = None

    @property
    def anchor_box(self):
        whole = [o.anchor_box for o in self.obs if not o.det.get("edge_cut")] or [o.anchor_box for o in self.obs]
        return tuple(np.median(np.array(whole), axis=0))

    def best(self) -> Observation:
        rank = {"clear": 2, "partial": 1, "unreadable": 0}
        return max(self.obs, key=lambda o: (rank.get(o.det.get("legibility"), 0),
                                            not o.det.get("edge_cut", False),
                                            len(o.det.get("spine_text", ""))))


def overlap(a, b) -> float:
    """Intersection over the smaller box, per axis, take the weaker axis. A spine cut by the
    frame border is a sliver of the whole spine: IoU calls that a different book, this does not."""
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    mw, mh = max(1e-6, min(a[2] - a[0], b[2] - b[0])), max(1e-6, min(a[3] - a[1], b[3] - b[1]))
    ox, oy = ix / mw, iy / mh
    # thin spines: a few px of jitter on a 12 px box breaks the overlap ratio, but two boxes
    # whose centres nearly coincide along the narrow axis are still the same book
    if a[2] - a[0] < a[3] - a[1]:          # upright: narrow axis is x
        if abs((a[0] + a[2]) - (b[0] + b[2])) / 2 < 0.3 * mw:
            ox = max(ox, 0.75)
    elif abs((a[1] + a[3]) - (b[1] + b[3])) / 2 < 0.3 * mh:
        oy = max(oy, 0.75)
    return min(ox, oy)


def snap_edges(gray: np.ndarray, box, frac: float = 0.006) -> tuple:
    """Move a box's left/right edges to the strongest vertical image edge nearby.

    Model boxes come on a 0-1000 grid (~1.3-2 px a step) and are a little loose; on a 1.5 cm
    spine that is +/-10 %. Spines meet at a visible boundary (colour change, shadow), so the
    true edge is the column with the largest horizontal gradient within a few pixels."""
    h, w = gray.shape[:2]
    x0, y0, x1, y1 = box
    r = max(2, int(frac * w))
    ya, yb = int(y0 + 0.25 * (y1 - y0)), int(y0 + 0.75 * (y1 - y0))
    if yb - ya < 4 or x1 - x0 < 3 * r:
        return box
    band = gray[max(0, ya):min(h, yb)].astype(np.float32)
    gx = np.abs(np.diff(band, axis=1)).mean(axis=0)            # column profile of |d/dx|
    def best(x):
        lo, hi = max(0, int(x) - r), min(len(gx), int(x) + r + 1)
        if hi - lo < 3:
            return x
        seg = gx[lo:hi]
        k = int(np.argmax(seg))
        # only snap to a clear edge, not to noise in a flat region
        return lo + k + 1.0 if seg[k] > 2.0 * np.median(seg) + 1.0 else x
    return best(x0), y0, best(x1), y1


def merge_books(frames: list[registration.Frame], chains: list[registration.Chain],
                detections: dict[int, dict], thr: float = 0.5, load=None) -> list[Book]:
    """load(frame) -> BGR image enables edge snapping; without it boxes are used as returned."""
    books: list[Book] = []
    for ci, chain in enumerate(chains):
        per_frame: dict[int, list[Observation]] = {}
        for fi in chain.frames:
            det = detections.get(fi)
            if not det:
                continue
            H = chain.to_anchor[fi]
            P = chain.to_plane(fi, "shelf")
            gray = cv2.cvtColor(load(frames[fi]), cv2.COLOR_BGR2GRAY) if load else None
            for d in det.get("books", []):
                if len(d.get("box_2d", [])) != 4:
                    continue
                bpx = to_px(d["box_2d"], frames[fi].img_shape)
                if gray is not None:
                    if d.get("orientation", "upright") == "flat":
                        # a lying book's thickness is vertical: snap top/bottom on the transposed image
                        y0, x0, y1, x1 = snap_edges(gray.T, (bpx[1], bpx[0], bpx[3], bpx[2]))
                        bpx = (x0, y0, x1, y1)
                    else:
                        bpx = snap_edges(gray, bpx)
                abox = registration.box_to_anchor(H, bpx)
                dims = scale.box_size_cm(P, bpx) if P is not None and not d.get("edge_cut") else None
                per_frame.setdefault(fi, []).append(Observation(fi, Path(frames[fi].path).name, bpx, abox, d, dims))
        cluster: list[Book] = []
        # whole views first, cut-off views after: a sliver at the frame border must not claim a
        # neighbour's cluster before that neighbour's own whole view arrives
        for cut in (False, True):
            for fi in chain.frames:
                obs = [o for o in per_frame.get(fi, []) if bool(o.det.get("edge_cut")) == cut]
                # a view cut by the frame border only joins a book seen whole elsewhere; on its
                # own it is often a neighbour's sliver, and every spine in a full pan is seen whole
                _assign(cluster, obs, thr, ci, create=not cut)
        books.extend(_absorb(cluster, thr))
    return books


def _assign(cluster: list[Book], obs: list[Observation], thr: float, ci: int, create: bool) -> None:
    """One frame's detections against the clusters, best pairs first, one-to-one. Greedy per
    detection let one wrong pick block a neighbour and cascade along the shelf."""
    pairs = sorted(((overlap(b.anchor_box, o.anchor_box), i, j) for j, o in enumerate(obs)
                    for i, b in enumerate(cluster) if _compatible(b, o)), reverse=True)
    used_b, used_o = set(), set()
    for sc, i, j in pairs:
        if sc < thr:
            break
        if i in used_b or j in used_o:
            continue
        cluster[i].obs.append(obs[j]); used_b.add(i); used_o.add(j)
    for j, o in enumerate(obs):
        if j not in used_o and create:
            cluster.append(Book(ci, [o]))


def _absorb(cluster: list[Book], thr: float) -> list[Book]:
    """Second pass: two clusters that overlap and were never seen in the same frame are one book
    that the first pass split (typically a cut-off view seen before the whole spine)."""
    changed = True
    while changed:
        changed = False
        for i, a in enumerate(cluster):
            for b in cluster[i + 1:]:
                frames_a = {o.frame_idx for o in a.obs}
                if frames_a & {o.frame_idx for o in b.obs}:
                    continue
                if overlap(a.anchor_box, b.anchor_box) >= thr and _texts_agree(a, b):
                    a.obs.extend(b.obs); cluster.remove(b); changed = True
                    break
            if changed:
                break
    return cluster


def _texts_agree(a: Book, b: Book) -> bool:
    x = a.best().det.get("spine_text", "").strip().lower()
    y = b.best().det.get("spine_text", "").strip().lower()
    return not (len(x) >= 6 and len(y) >= 6) or fuzz.token_set_ratio(x, y) >= 55


def _compatible(book: Book, ob: Observation) -> bool:
    """Two detections can be one book only if they come from different frames and, when
    both spines were legible, the text agrees."""
    if any(o.frame_idx == ob.frame_idx for o in book.obs):
        return False
    a = book.best().det.get("spine_text", "").strip().lower()
    b = ob.det.get("spine_text", "").strip().lower()
    if len(a) >= 6 and len(b) >= 6:
        return fuzz.token_set_ratio(a, b) >= 55
    return True


def refine_thickness(books: list[Book], chains, frames, touch_cm: float = 1.0) -> None:
    """Thickness from shared edges. Upright books on a shelf touch, so the boundary between two
    neighbours is seen twice per view (right edge of one, left edge of the next): averaging
    both, over every view, halves the edge noise that dominates thin spines."""
    for ci, chain in enumerate(chains):
        rows = []
        for b in books:
            if b.chain_idx != ci or any(o.det.get("orientation") == "flat" for o in b.obs):
                continue
            ls, rs, ys = [], [], []
            for o in b.obs:
                P = chain.to_plane(o.frame_idx, "shelf")
                if P is None or o.det.get("edge_cut"):
                    continue
                x0, y0, x1, y1 = o.box_px
                ym = (y0 + y1) / 2
                l, r = scale.apply(P, [(x0, ym), (x1, ym)])
                ls.append(l[0]); rs.append(r[0]); ys.append((l[1] + r[1]) / 2)
            if ls:
                rows.append([b, statistics.median(ls), statistics.median(rs), statistics.median(ys)])
        rows.sort(key=lambda r: (round(r[3] / 15), r[1]))       # shelf row, then left to right
        edges = [[r[1], r[2]] for r in rows]
        for i in range(len(rows) - 1):
            a, b = rows[i], rows[i + 1]
            if abs(a[3] - b[3]) < 15 and abs(a[2] - b[1]) < touch_cm:
                mid = (a[2] + b[1]) / 2
                edges[i][1] = mid; edges[i + 1][0] = mid
        for r, (l, rr) in zip(rows, edges):
            if rr > l:
                r[0].refined_thickness_cm = round(rr - l, 1)


def spine_dimensions(book: Book) -> tuple[float | None, float | None]:
    """(height_cm, thickness_cm) as the median over un-cut, scaled observations.

    Upright books: height is the box's vertical extent. Flat books: the spine runs
    horizontally, so the axes swap.
    """
    hs, ts = [], []
    for o in book.obs:
        if o.dims_cm is None:
            continue
        w, h = o.dims_cm
        if o.det.get("orientation") == "flat":
            hs.append(w); ts.append(h)
        else:
            hs.append(h); ts.append(w)
    if not hs:
        return None, None
    t = book.refined_thickness_cm if book.refined_thickness_cm else statistics.median(ts)
    return round(statistics.median(hs), 1), round(t, 1)


def sharpness(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def merge_across_chains(books: list[Book]) -> list[Book]:
    """Without markers the sweep splits into unregistered chains, so one spine seen on the way
    along and again on the way back becomes two books (126 counted against 31 on a real sweep).
    Across chains only, books whose legible spine text is identical after normalising (letters
    and digits kept, so 'Volume I' and 'Volume II' stay apart) are the same book.
    Unreadable spines are never merged."""
    def key(b: Book) -> str:
        return re.sub(r"[^a-z0-9]", "", b.best().det.get("spine_text", "").lower())
    out: list[Book] = []
    by_key: dict[str, Book] = {}
    for b in books:
        k = key(b)
        first = by_key.get(k) if len(k) >= 8 else None
        if first is not None and first.chain_idx != b.chain_idx:
            first.obs.extend(b.obs)
            continue
        if len(k) >= 8 and k not in by_key:
            by_key[k] = b
        out.append(b)
    return out
