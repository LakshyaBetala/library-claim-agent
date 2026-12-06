"""Offline check of the measurement path (no API key, no network).

A synthetic shelf with books of known size and one 15 cm marker is rendered at 10 px/cm,
then "filmed" by a camera panning across it with mild perspective. The vision model is
replaced by a perfect detector that returns the true spine boxes in each frame, so what is
being tested is everything this repo computes itself: marker scale, frame registration,
de-duplication across frames, spine dimensions, shelf run and the packet totals.

Run: .venv/Scripts/python -m pytest tests/test_geometry.py -q   (or plain python)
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

from pipeline import books as B, registration, scale  # noqa: E402

PX_PER_CM = 10
W_CM, H_CM = 400, 100
FRAME = (1280, 720)


def make_scene(seed=0, stack=False):
    rng = np.random.default_rng(seed)
    img = (rng.integers(90, 160, (H_CM * PX_PER_CM, W_CM * PX_PER_CM, 3))).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 3)
    truth, x = [], 20.0                       # books on one shelf row, base at y=70 cm
    while x < 385:
        if stack and 200 <= x < 232:          # a pile of books lying flat, spines facing out
            y = 70.0
            for _ in range(6):
                t, L = float(rng.uniform(2.0, 4.5)), float(rng.uniform(22.0, 28.0))
                col = tuple(int(c) for c in rng.integers(20, 235, 3))
                cv2.rectangle(img, (int(x * PX_PER_CM), int((y - t) * PX_PER_CM)), (int((x + L) * PX_PER_CM) - 1, int(y * PX_PER_CM) - 1), col, -1)
                for _ in range(10):
                    cv2.circle(img, (int(rng.uniform(x, x + L) * PX_PER_CM), int(rng.uniform(y - t, y) * PX_PER_CM)), 2,
                               tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
                truth.append({"x0": x, "y0": y - t, "x1": x + L, "y1": y, "t": t, "h": L, "flat": True})
                y -= t
            x += 28.5
            continue
        t, h = float(rng.uniform(1.5, 5.0)), float(rng.uniform(17.0, 28.0))
        x0, x1, y1 = x, x + t, 70.0
        y0 = y1 - h
        col = tuple(int(c) for c in rng.integers(20, 235, 3))
        cv2.rectangle(img, (int(x0 * PX_PER_CM), int(y0 * PX_PER_CM)), (int(x1 * PX_PER_CM) - 1, int(y1 * PX_PER_CM)), col, -1)
        # texture so SIFT has something to hold on to
        for _ in range(12):
            px = int(rng.uniform(x0, x1) * PX_PER_CM); py = int(rng.uniform(y0, y1) * PX_PER_CM)
            cv2.circle(img, (px, py), int(rng.integers(2, 6)), tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
        truth.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "t": t, "h": h})
        x = x1 + float(rng.uniform(0.0, 0.3))
    # 15 cm marker (id 3 = shelf unit) on the shelf front, below the books
    m = cv2.aruco.generateImageMarker(scale.ARUCO_DICT, 3, 150)
    pad = np.full((170, 170), 255, np.uint8); pad[10:160, 10:160] = m
    img[720 - 10:720 + 160, 60 * PX_PER_CM - 10:60 * PX_PER_CM + 160] = cv2.cvtColor(pad, cv2.COLOR_GRAY2BGR)
    return img, truth


def film(scene, out_dir: Path, n=14):
    """Pan left to right with a slight keystone; returns per-frame homographies scene->frame."""
    out_dir.mkdir(parents=True, exist_ok=True)
    hs = []
    for i in range(n):
        half = 840 * FRAME[0] / FRAME[1] / 2          # keep the frame's aspect ratio
        cx = half + 10 + i * (W_CM * PX_PER_CM - 2 * half - 20) / (n - 1)
        src = np.float32([[cx - half, 60], [cx + half, 60], [cx + half, 900], [cx - half, 900]])
        k = 18 * np.sin(i / n * np.pi)       # perspective varies along the pan
        dst = np.float32([[0 + k, 0], [FRAME[0] - k, 20], [FRAME[0], FRAME[1]], [0, FRAME[1] - 20]])
        H = cv2.getPerspectiveTransform(src, dst)
        frame = cv2.warpPerspective(scene, H, FRAME)
        cv2.imwrite(str(out_dir / f"f_{i * 700:07d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        hs.append(H)
    return hs


def fake_detect(truth, Hs):
    def detect(path, cache_dir):
        i = int(Path(path).stem.split("_")[1]) // 700
        H = Hs[i]
        out = []
        for b in truth:
            pts = np.float32([[b["x0"], b["y0"]], [b["x1"], b["y0"]], [b["x1"], b["y1"]], [b["x0"], b["y1"]]]) * PX_PER_CM
            q = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H).reshape(-1, 2)
            x0, y0 = q.min(0); x1, y1 = q.max(0)
            if x1 < 0 or x0 > FRAME[0]:
                continue
            cut = x0 < 0 or x1 > FRAME[0]
            box = [int(max(0, y0) / FRAME[1] * 1000), int(max(0, x0) / FRAME[0] * 1000),
                   int(min(FRAME[1], y1) / FRAME[1] * 1000), int(min(FRAME[0], x1) / FRAME[0] * 1000)]
            out.append({"box_2d": box, "orientation": "flat" if b.get("flat") else "upright", "spine_text": "", "legibility": "unreadable",
                        "edge_cut": bool(cut)})
        return {"books": out, "shelf_units": [], "capture_problems": []}
    return detect


def test_count_and_dimensions(tmp=ROOT / ".test_sweep"):
    shutil.rmtree(tmp, ignore_errors=True)
    scene, truth = make_scene()
    Hs = film(scene, tmp / "frames")
    frames = []
    for p in sorted((tmp / "frames").glob("*.jpg")):
        img = cv2.imread(str(p))
        f = registration.Frame(idx=len(frames), path=str(p), t=0, img_shape=img.shape)
        f.markers = scale.detect_markers(img)
        frames.append(f)
    assert any(f.markers for f in frames), "marker not detected"
    chains = registration.build_chains(frames, lambda f: cv2.imread(f.path))
    assert len(chains) == 1, f"registration broke into {len(chains)} chains"
    det = fake_detect(truth, Hs)
    detections = {f.idx: det(f.path, None) for f in frames}
    books = B.merge_books(frames, chains, detections, load=lambda f: cv2.imread(f.path))
    B.refine_thickness(books, chains, frames)
    count_err = abs(len(books) - len(truth)) / len(truth)
    assert count_err <= 0.05, f"count {len(books)} vs true {len(truth)}"

    # match each merged book to the truth by anchor-plane position, compare dimensions
    P = chains[0].plane
    errs_h, errs_t = [], []
    for b in books:
        h, t = B.spine_dimensions(b)
        if h is None:
            continue
        x0, y0, x1, y1 = b.anchor_box
        cx = scale.apply(P, [((x0 + x1) / 2, (y0 + y1) / 2)])[0][0]   # cm from marker's left edge
        true = min(truth, key=lambda tb: abs((tb["x0"] + tb["x1"]) / 2 - 60 - cx))
        errs_h.append(abs(h - true["h"]) / true["h"]); errs_t.append(abs(t - true["t"]) / true["t"])
    print(f"books {len(books)}/{len(truth)}  height err median {np.median(errs_h):.1%} max {max(errs_h):.1%}  "
          f"thickness err median {np.median(errs_t):.1%} 90th {np.percentile(errs_t, 90):.1%}")
    assert np.median(errs_h) < 0.05 and np.percentile(errs_h, 90) < 0.15
    assert np.median(errs_t) < 0.15

    from pipeline import room
    spines = []
    for fi in chains[0].frames:
        Pf = chains[0].to_plane(fi, "shelf")
        for d in detections[fi]["books"]:
            if not d["edge_cut"]:
                bx = B.to_px(d["box_2d"], frames[fi].img_shape)
                q = scale.apply(Pf, [(bx[0], bx[1]), (bx[2], bx[3])])
                spines.append((min(q[:, 0]), max(q[:, 0]), (q[0, 1] + q[1, 1]) / 2))
    run = room._shelf_run_cm(spines)
    true_run = truth[-1]["x1"] - truth[0]["x0"]
    print(f"shelf run {run:.1f} cm vs true span {true_run:.1f} cm")
    assert abs(run - true_run) / true_run < 0.05
    return tmp, frames, chains, books, detections


if __name__ == "__main__":
    test_count_and_dimensions()
    print("ok")


def noisy(detect, sigma_px=4.0, drop=0.10, seed=7):
    """A realistic detector: loose/jittered boxes and missed spines."""
    rng = np.random.default_rng(seed)
    def run(path, cache_dir):
        d = detect(path, cache_dir)
        out = []
        for b in d["books"]:
            if rng.random() < drop:
                continue
            y0, x0, y1, x1 = b["box_2d"]
            j = lambda v, s: int(np.clip(v + rng.normal(0, s), 0, 1000))
            sx, sy = sigma_px / FRAME[0] * 1000, sigma_px / FRAME[1] * 1000
            out.append({**b, "box_2d": [j(y0, sy), j(x0, sx), j(y1, sy), j(x1, sx)]})
        return {**d, "books": out}
    return run


def test_noisy_detector(tmp=ROOT / ".test_sweep_noisy"):
    shutil.rmtree(tmp, ignore_errors=True)
    scene, truth = make_scene()
    Hs = film(scene, tmp / "frames")
    frames = []
    for p in sorted((tmp / "frames").glob("*.jpg")):
        img = cv2.imread(str(p))
        f = registration.Frame(idx=len(frames), path=str(p), t=0, img_shape=img.shape)
        f.markers = scale.detect_markers(img)
        frames.append(f)
    chains = registration.build_chains(frames, lambda f: cv2.imread(f.path))
    det = noisy(fake_detect(truth, Hs))
    books = B.merge_books(frames, chains, {f.idx: det(f.path, None) for f in frames}, load=lambda f: cv2.imread(f.path))
    B.refine_thickness(books, chains, frames)
    P = chains[0].plane
    eh, et = [], []
    for b in books:
        h, t = B.spine_dimensions(b)
        if h is None:
            continue
        x0, y0, x1, y1 = b.anchor_box
        cx = scale.apply(P, [((x0 + x1) / 2, (y0 + y1) / 2)])[0][0]
        tb = min(truth, key=lambda tb: abs((tb["x0"] + tb["x1"]) / 2 - 60 - cx))
        eh.append(abs(h - tb["h"]) / tb["h"]); et.append(abs(t - tb["t"]) / tb["t"])
    within = np.mean([max(a, b) <= 0.15 for a, b in zip(eh, et)])
    print(f"noisy: books {len(books)}/{len(truth)}  h med {np.median(eh):.1%}  t med {np.median(et):.1%}  "
          f"both within 15%: {within:.0%}")
    assert abs(len(books) - len(truth)) / len(truth) <= 0.05
    assert within >= 0.7


def test_flat_stack(tmp=ROOT / ".test_sweep_stack"):
    shutil.rmtree(tmp, ignore_errors=True)
    scene, truth = make_scene(stack=True)
    Hs = film(scene, tmp / "frames")
    frames = []
    for p in sorted((tmp / "frames").glob("*.jpg")):
        img = cv2.imread(str(p))
        f = registration.Frame(idx=len(frames), path=str(p), t=0, img_shape=img.shape)
        f.markers = scale.detect_markers(img)
        frames.append(f)
    chains = registration.build_chains(frames, lambda f: cv2.imread(f.path))
    det = noisy(fake_detect(truth, Hs))
    books = B.merge_books(frames, chains, {f.idx: det(f.path, None) for f in frames}, load=lambda f: cv2.imread(f.path))
    B.refine_thickness(books, chains, frames)
    flat = [b for b in books if b.best().det["orientation"] == "flat"]
    P = chains[0].plane
    errs = []
    for b in flat:
        h, t = B.spine_dimensions(b)
        x0, y0, x1, y1 = b.anchor_box
        c = scale.apply(P, [((x0 + x1) / 2, (y0 + y1) / 2)])[0]
        tb = min((tb for tb in truth if tb.get("flat")), key=lambda tb: abs((tb["y0"] + tb["y1"]) / 2 - 72 - c[1]))
        errs.append((abs(h - tb["h"]) / tb["h"], abs(t - tb["t"]) / tb["t"]))
    n_flat = sum(1 for tb in truth if tb.get("flat"))
    ok = sum(max(e) <= 0.15 for e in errs)
    print(f"stack: total {len(books)}/{len(truth)}, flat {len(flat)}/{n_flat}, flat dims within 15%: {ok}/{len(errs)}")
    assert len(flat) == n_flat
    assert abs(len(books) - len(truth)) / len(truth) <= 0.05
    assert ok >= 0.8 * len(errs)
