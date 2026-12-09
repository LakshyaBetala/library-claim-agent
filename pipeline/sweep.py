"""Batch pipeline: one sweep directory in, claim_packet.json + report.html out.

sweeps/<id>/
  session.json        id, captured_at, device, duration_s, country, corrections[], transcript[]
  frames/f_<ms>.jpg   full-resolution stills uploaded during the sweep (ms since start)
  cache/              every model answer and fetched page, so a re-run is free and auditable

Models only see pixels and return boxes/text. Counting, measuring, matching, pricing,
totals and the review queue are all computed here.
"""
from __future__ import annotations

import datetime as dt
import copy
import json
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import books as B
from . import gemini, identify, items as IT, packet, pricing, registration, room, scale

WORKERS = int(__import__('os').getenv('PIPELINE_WORKERS', '16'))
SECOND_COUNTRY = {"IN": "US", "US": "IN"}


def load_frames(sweep: Path) -> list[registration.Frame]:
    out = []
    for p in sorted((sweep / "frames").glob("f_*.jpg")):
        ms = int(re.search(r"f_(\d+)", p.stem).group(1))
        img = cv2.imread(str(p))
        if img is None:
            continue
        f = registration.Frame(idx=len(out), path=str(p), t=ms / 1000, img_shape=img.shape)
        f.markers = scale.detect_markers(img)
        f.sharp = B.sharpness(cv2.resize(img, None, fx=0.5, fy=0.5))
        out.append(f)
    return out


def select_keyframes(frames, min_gap_s: float = 0.6):
    """Sharpest frame in each short window, and never a frame far blurrier than the sweep's norm."""
    if not frames:
        return []
    floor = 0.35 * statistics.median(f.sharp for f in frames)
    keep, window = [], []
    for f in frames:
        if window and f.t - window[0].t >= min_gap_s:
            best = max(window, key=lambda x: x.sharp)
            if best.sharp >= floor or best.markers:
                keep.append(best)
            window = []
        window.append(f)
    if window:
        keep.append(max(window, key=lambda x: x.sharp))
    for i, f in enumerate(keep):
        f.idx = i
    return keep


def detection_frames(chain, frames, cached: set[str] = frozenset(), overlap: float = 0.45) -> list[int]:
    """Frames to send to the vision model: a new one each time the view has moved by about
    (1 - overlap) of a frame width, so every spine is seen at least twice without paying
    for near-duplicates. Within each stretch, a frame the live worker already read during
    the sweep is preferred: its answer is cached, so it costs nothing after end_sweep."""
    keep, last, stretch = [], None, []
    for fi in chain.frames:
        h, w = frames[fi].img_shape[:2]
        c = scale.apply(chain.to_anchor[fi], [(w / 2, h / 2)])[0]
        stretch.append(fi)
        if last is None or np.linalg.norm(c - last) > (1 - overlap) * w or fi == chain.frames[-1]:
            hit = [x for x in stretch if Path(frames[x].path).stem in cached]
            pick = hit[-1] if hit else fi
            keep.append(pick)
            pc = scale.apply(chain.to_anchor[pick], [(w / 2, h / 2)])[0]
            last, stretch = pc, []
    return sorted(set(keep))


# Without markers frames can't be registered, so every keyframe becomes a detection frame
# (a 3-minute sweep gave ~140 and the packet missed the 5-minute bar). Cap it.
MAX_DETECT = int(__import__('os').getenv('MAX_DETECT_FRAMES', '24'))


def cap_detection(det_idx: list[int], frames, cached: set[str], cap: int) -> list[int]:
    """Keep frames already read live (free), then fill evenly across the rest of the sweep."""
    if len(det_idx) <= cap:
        return det_idx
    free = [i for i in det_idx if Path(frames[i].path).stem in cached][:cap]
    taken = set(free)
    rest = [i for i in det_idx if i not in taken]
    need = cap - len(free)
    picked = [rest[int(k * len(rest) / need)] for k in range(need)] if need > 0 else []
    return sorted(taken | set(picked))


def run(sweep: Path, log=print) -> dict:
    t0 = time.monotonic()
    session = json.loads((sweep / "session.json").read_text(encoding="utf-8"))
    country = session.get("country", "IN")
    cache = sweep / "cache"; cache.mkdir(exist_ok=True)

    frames = select_keyframes(load_frames(sweep))
    log(f"{len(frames)} keyframes")
    chains = registration.build_chains(frames, lambda f: cv2.imread(f.path))
    log(f"{len(chains)} chains: " + ", ".join(f"{c.kind}:{c.marker_id}({len(c.frames)})" for c in chains))

    cached = {p.stem[len("spines_"):] for p in cache.glob("spines_*.json")}
    det_idx = sorted({fi for c in chains for fi in detection_frames(c, frames, cached)})
    det_idx = cap_detection(det_idx, frames, cached, MAX_DETECT)
    log(f"{len(det_idx)} detection frames, {sum(Path(frames[i].path).stem in cached for i in det_idx)} already read live")
    wall_chains = [c for c in chains if "wall" in c.by_kind]
    with ThreadPoolExecutor(WORKERS) as ex:
        spine_f = {fi: ex.submit(B.detect_spines, frames[fi].path, cache) for fi in det_idx}
        item_f = {fi: ex.submit(IT.detect_items, frames[fi].path, cache) for fi in det_idx[::2]}
        walls_f = [ex.submit(room.measure_wall, c, frames, cache) for c in wall_chains]
        spines = {fi: _safe(f, {"books": [], "shelf_units": [], "capture_problems": ["detection failed"]})
                  for fi, f in spine_f.items()}
        item_dets = {fi: _safe(f, {"items": []}) for fi, f in item_f.items()}
        walls = [_safe(f, None) for f in walls_f]
    log(f"detections done at {time.monotonic() - t0:.0f}s")

    books = B.merge_books(frames, chains, spines, load=lambda f: cv2.imread(f.path))
    books = B.merge_across_chains(books)
    B.refine_thickness(books, chains, frames)
    corrections = session.get("corrections", [])
    excluded_chains = _excluded_chains(corrections, frames, chains)

    # identify + price (network-bound)
    def work(book):
        det = book.best().det
        ident = identify.apply_consensus(identify.identify(det, cache),
                                         identify.view_consensus([o.det for o in book.obs], det.get("title", "")))
        flags = pricing.rarity_flags(det, ident)
        flags += _book_notes(book, corrections, frames)
        price = pricing.price_book(ident, country, cache, flags) if ident["status"] == "identified" else None
        return ident, price
    with ThreadPoolExecutor(WORKERS) as ex:
        results = list(ex.map(work, books))
    log(f"identified/priced at {time.monotonic() - t0:.0f}s")

    found_items = IT.merge_items(frames, chains, item_dets)
    # Unregistered frames repeat the same object many times (73 searches, 290 s on one sweep):
    # search once per distinct item and reuse that sourced price for its repeats.
    keys = [_item_key(it.det, _art_said_print(it, corrections, frames)) for it in found_items]
    first = {}
    for it, k in zip(found_items, keys):
        first.setdefault(k, it)
    with ThreadPoolExecutor(max(WORKERS, 24)) as ex:
        priced = dict(zip(first, ex.map(lambda it: IT.price_item(
            it.det, country, cache, is_print=_art_said_print(it, corrections, frames)), first.values())))
    item_prices = [copy.deepcopy(priced[k]) for k in keys]

    room_info, room_review = room.room_summary([w for w in walls if w])
    shelf_chains = [c for c in chains if "shelf" in c.by_kind and c not in excluded_chains]
    shelved_m2, shelf_run, units = room.shelving(shelf_chains, frames, spines)

    # second country: the same ten identified books, priced in another market
    second = SECOND_COUNTRY.get(country, "US")
    # books already sent to appraisal at home prove nothing about locale, so they are skipped;
    # the same rarity flags and spoken notes travel with the rest
    ten = [(b, r[0]) for b, r in zip(books, results) if r[0]["status"] == "identified"
           and r[1] and not r[1]["needs_appraisal"]
           and b.chain_idx not in {chains.index(c) for c in excluded_chains}][:10]
    flags_for = lambda b, i: pricing.rarity_flags(b.best().det, i) + _book_notes(b, corrections, frames)
    with ThreadPoolExecutor(WORKERS) as ex:
        second_prices = list(ex.map(lambda bi: pricing.price_book(bi[1], second, cache, flags_for(*bi)), ten))

    out = packet.build(session=session, frames=frames, chains=chains, books=books, results=results,
                       excluded_chains=excluded_chains, items=found_items, item_prices=item_prices,
                       room_info=room_info, room_review=room_review, shelved_m2=shelved_m2,
                       shelf_run=shelf_run, units=units, spines=spines,
                       second=(second, [(b, i, p) for (b, i), p in zip(ten, second_prices)]),
                       ledger=gemini.ledger_summary(), elapsed_s=round(time.monotonic() - t0, 1))
    packet.write(out, sweep)
    log(f"packet written in {time.monotonic() - t0:.0f}s, model cost ${out['run']['cost_usd']}")
    return out


def _safe(fut, default):
    try:
        return fut.result()
    except Exception as exc:   # one failed frame must not sink the sweep; it is reported
        if isinstance(default, dict):
            return {**default, "capture_problems": [f"model call failed: {exc}"[:200]]}
        return default


# ---- voice corrections: each is anchored to the moment it was spoken -----------------

def _frame_at(t: float, frames) -> int | None:
    if not frames:
        return None
    return min(range(len(frames)), key=lambda i: abs(frames[i].t - t))


def _excluded_chains(corrections, frames, chains):
    out = []
    for c in corrections:
        if c.get("kind") == "exclude_here":
            fi = _frame_at(c.get("t_s", 0), frames)
            for ch in chains:
                if fi in ch.frames and ch not in out:
                    out.append(ch)
    return out


def _centre_book_obs(book, fi, frames):
    for o in book.obs:
        if abs(frames[o.frame_idx].t - frames[fi].t) <= 1.5:
            h, w = frames[o.frame_idx].img_shape[:2]
            x0, y0, x1, y1 = o.box_px
            return abs((x0 + x1) / 2 - w / 2) / w
    return None


def _book_notes(book, corrections, frames) -> list[str]:
    """'that one is a first edition' -> the book nearest the centre of the frame at that moment."""
    out = []
    for c in corrections:
        if c.get("kind") != "book_note":
            continue
        fi = _frame_at(c.get("t_s", 0), frames)
        if fi is None:
            continue
        d = _centre_book_obs(book, fi, frames)
        if d is not None and d < 0.08:
            out.append(f"policyholder said: {c.get('text', '')}")
    return out


def _item_key(det: dict, is_print: bool) -> tuple:
    """Same category + same wording + same brand = same object for pricing purposes."""
    norm = lambda v: " ".join(str(v or "").lower().split())
    return (norm(det.get("category")), norm(det.get("description")), norm(det.get("brand_model")), is_print)


def _art_said_print(item, corrections, frames) -> bool:
    if item.det["category"] not in ("art", "portrait"):
        return False
    for c in corrections:
        if c.get("kind") in ("item_is_print", "item_is_original"):
            fi = _frame_at(c.get("t_s", 0), frames)
            if any(abs(frames[o["frame_idx"]].t - frames[fi].t) <= 2.0 for o in item.obs):
                return c["kind"] == "item_is_print"
    return False


if __name__ == "__main__":
    import sys
    run(Path(sys.argv[1]))
