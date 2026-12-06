"""Register consecutive sweep frames onto a common plane.

A shelf front and a wall are planes, so consecutive frames of the same surface are related
by a homography. Chaining those homographies gives every frame in a pan a transform into one
anchor frame. That does two jobs:

  * de-duplication: the same spine seen in five frames lands on the same anchor-frame box,
    so it is counted once;
  * scale propagation: only the anchor needs to see the marker; every other frame in the
    chain inherits the metric transform.

A chain breaks when registration fails (the camera turned to a different surface, motion
blur, or too little texture). A chain without any marker is still de-duplicated but has no
metric scale, and its measurements are left blank and sent to review.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import scale

WORK_PX = 1280          # register on downscaled copies for speed
MIN_INLIERS = 60
MIN_INLIER_RATIO = 0.35

_sift = cv2.SIFT_create(nfeatures=4000)
_matcher = cv2.BFMatcher(cv2.NORM_L2)


@dataclass
class Frame:
    idx: int
    path: str
    t: float
    img_shape: tuple
    markers: list = field(default_factory=list)
    _kp: tuple | None = None
    _scale: float = 1.0


@dataclass
class Chain:
    frames: list[int]                      # frame indices in time order
    anchor: int                            # frame index whose pixels are the chain's frame
    to_anchor: dict[int, np.ndarray]       # frame idx -> H (frame px -> anchor px)
    plane: np.ndarray | None = None        # H (anchor px -> plane cm) of the primary marker
    marker_id: int | None = None
    kind: str = "unknown"                  # shelf | wall | unknown (primary marker's kind)
    planes: dict = field(default_factory=dict)      # marker id -> H (anchor px -> that marker's plane, cm)
    by_kind: dict = field(default_factory=dict)     # "shelf"/"wall" -> most-seen marker id of that kind

    def to_plane(self, frame_idx: int, kind: str | None = None) -> np.ndarray | None:
        """frame px -> cm on the plane of this chain's marker of `kind` (primary if None).
        A shelf front and the wall behind it are different planes: books are only ever
        measured on a shelf marker's plane."""
        mid = self.marker_id if kind is None else self.by_kind.get(kind)
        if mid is None or frame_idx not in self.to_anchor:
            return None
        return self.planes[mid] @ self.to_anchor[frame_idx]


def _features(frame: Frame, img: np.ndarray):
    if frame._kp is None:
        h, w = img.shape[:2]
        s = WORK_PX / max(h, w) if max(h, w) > WORK_PX else 1.0
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s != 1.0 else img
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        kp, des = _sift.detectAndCompute(gray, None)
        frame._kp, frame._scale = (kp, des), s
    return frame._kp, frame._scale


def pair_homography(fa: Frame, ia: np.ndarray, fb: Frame, ib: np.ndarray):
    """Return (H mapping fa px -> fb px, inliers, ratio) or (None, n, r)."""
    (kpa, da), sa = _features(fa, ia)
    (kpb, db), sb = _features(fb, ib)
    if da is None or db is None or len(kpa) < 20 or len(kpb) < 20:
        return None, 0, 0.0
    good = []
    for pair in _matcher.knnMatch(da, db, k=2):
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
            good.append(pair[0])
    if len(good) < MIN_INLIERS:
        return None, len(good), 0.0
    pa = np.float32([kpa[m.queryIdx].pt for m in good]) / sa
    pb = np.float32([kpb[m.trainIdx].pt for m in good]) / sb
    H, mask = cv2.findHomography(pa, pb, cv2.RANSAC, 4.0 / min(sa, sb))
    if H is None:
        return None, 0, 0.0
    inl = int(mask.sum())
    ratio = inl / len(good)
    if inl < MIN_INLIERS or ratio < MIN_INLIER_RATIO or not _sane(H):
        return None, inl, ratio
    return H, inl, ratio


def _sane(H: np.ndarray) -> bool:
    """Reject degenerate homographies (mirror flips, huge scale jumps between neighbours)."""
    det = np.linalg.det(H[:2, :2])
    return 0.4 < det < 2.5 and abs(H[2, 0]) < 2e-3 and abs(H[2, 1]) < 2e-3


def build_chains(frames: list[Frame], load) -> list[Chain]:
    """Group frames into registered chains. `load(frame)` returns the BGR image."""
    chains: list[list[int]] = []
    links: dict[tuple[int, int], np.ndarray] = {}
    prev_img = None
    for i, f in enumerate(frames):
        img = load(f)
        if i == 0:
            chains.append([i])
        else:
            H, _, _ = pair_homography(frames[i - 1], prev_img, f, img)
            if H is None:
                chains.append([i])
            else:
                links[(i - 1, i)] = H          # prev px -> this px
                chains[-1].append(i)
        prev_img = img
    return [_anchor_chain(c, frames, links) for c in chains]


def _anchor_chain(idxs: list[int], frames: list[Frame], links) -> Chain:
    # Anchor on the frame with the best view of the chain's most frequent marker.
    counts: dict[int, int] = {}
    for i in idxs:
        for m in frames[i].markers:
            counts[m.id] = counts.get(m.id, 0) + 1
    marker_id = max(counts, key=counts.get) if counts else None
    best, best_q = idxs[len(idxs) // 2], -1.0
    if marker_id is not None:
        for i in idxs:
            for m in frames[i].markers:
                if m.id == marker_id:
                    q = scale.marker_quality(m, frames[i].img_shape)
                    if q > best_q:
                        best, best_q = i, q
    to_anchor = {best: np.eye(3)}
    # walk outwards from the anchor along the chain
    pos = idxs.index(best)
    for k in range(pos + 1, len(idxs)):          # later frames: invert prev->this
        a, b = idxs[k - 1], idxs[k]
        to_anchor[b] = to_anchor[a] @ np.linalg.inv(links[(a, b)])
    for k in range(pos - 1, -1, -1):             # earlier frames: this->next
        a, b = idxs[k], idxs[k + 1]
        to_anchor[a] = to_anchor[b] @ links[(a, b)]
    chain = Chain(frames=idxs, anchor=best, to_anchor=to_anchor, marker_id=marker_id)
    # every marker in the chain gets its own plane. All views of the marker are fitted
    # together (corners mapped into the anchor frame), not just the best one: one view's
    # corner noise, extrapolated across a 4 m wall, is what limited wall accuracy.
    for mid in counts:
        views = [(i, m) for i in idxs for m in frames[i].markers if m.id == mid]
        q = [scale.marker_quality(m, frames[i].img_shape) for i, m in views]
        good = [v for v, qq in zip(views, q) if qq >= 0.5 * max(q)]
        S = scale.MARKER_SIZE_CM
        dst = np.array([[0, 0], [S, 0], [S, S], [0, S]] * len(good), dtype=np.float64)
        src = np.vstack([scale.apply(to_anchor[i], m.corners) for i, m in good])
        H, _ = cv2.findHomography(src, dst, 0)
        if H is None:
            i, m = good[0]
            H = scale.image_to_plane(m) @ np.linalg.inv(to_anchor[i])
        chain.planes[mid] = H
        kind = good[0][1].kind
        if kind != "unknown" and (kind not in chain.by_kind or counts[mid] > counts[chain.by_kind[kind]]):
            chain.by_kind[kind] = mid
    if marker_id is not None:
        chain.plane = chain.planes[marker_id]
        chain.kind = next(m for m in frames[best].markers if m.id == marker_id).kind
    return chain


def box_to_anchor(H: np.ndarray, box) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = box
    pts = scale.apply(H, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0
