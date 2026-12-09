"""Stage: non-book contents.

Detection and description come from a vision model, restricted to what is visible: a brand
or model is filled only when a logo or model text can be read. Dimensions come from the
metric plane, and only for items that sit on that plane (on a shelf front, hung on a wall);
anything else gets blank dimensions and a review line rather than a guess.

Prices come from retailer pages fetched during the run (same rule as books). With a
legible brand/model the item is priced; without one it gets a sourced range across
comparable listings. Art and portraits are never auto-priced unless the policyholder said
it is a print.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import gemini, registration, scale
from .books import to_px
from .pricing import CURRENCY, _schema_offers, fetch
from pipeline.fsutil import atomic_write

CATEGORIES = ["shelving", "furniture", "lighting", "electronics", "appliance", "art", "portrait",
              "rug", "decor", "plant", "musical_instrument", "collectible", "textile", "other"]

ITEM_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {"type": "array", "items": {"type": "object", "properties": {
            "box_2d": {"type": "array", "items": {"type": "integer"}},
            "category": {"type": "string", "enum": CATEGORIES},
            "description": {"type": "string", "description": "what it is, colour, style; no guesses about value"},
            "material": {"type": "string"},
            "brand_model": {"type": "string", "description": "only if a logo or model text is legible; else empty"},
            "brand_evidence": {"type": "string", "description": "the exact text/logo you read"},
            "mount": {"type": "string", "enum": ["on_shelf", "on_wall", "floor", "on_furniture", "ceiling"]},
            "edge_cut": {"type": "boolean"},
        }, "required": ["box_2d", "category", "description", "mount", "edge_cut"]}},
    },
    "required": ["items"],
}

ITEM_PROMPT = """List every object in this photo of a room that is NOT a book: shelving units,
furniture, lamps, electronics, appliances (e.g. a coffee machine), framed art and portraits,
rugs, plants, decor, instruments. Ignore the printed black-and-white square markers.

- box_2d: [ymin, xmin, ymax, xmax] on a 0-1000 scale around the whole object.
- brand_model: fill ONLY if you can read a logo or model text on the object. Copy what you
  read into brand_evidence. Never infer a brand from shape or style.
- mount: where it sits. on_wall for hung art, mirrors, wall shelves; on_shelf for things
  standing on a bookshelf.
- A bookshelf itself is category "shelving".
"""


def detect_items(frame_path: str | Path, cache_dir: Path) -> dict:
    cache = cache_dir / f"items_{Path(frame_path).stem}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    out = gemini.generate_json("items.detect", gemini.ITEMS_MODEL,
                               [gemini.image_part(frame_path), ITEM_PROMPT], ITEM_SCHEMA)
    atomic_write(cache, json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


@dataclass
class Item:
    chain_idx: int
    obs: list[dict] = field(default_factory=list)   # {frame_idx, frame_ref, anchor_box, det, dims}

    @property
    def det(self) -> dict:
        # the observation with a legible brand wins, then the largest un-cut view
        return max(self.obs, key=lambda o: (bool(o["det"].get("brand_model")), not o["det"].get("edge_cut"),
                                            _area(o["anchor_box"])))["det"]

    @property
    def anchor_box(self):
        return max(self.obs, key=lambda o: _area(o["anchor_box"]))["anchor_box"]


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def merge_items(frames, chains, detections: dict[int, dict], iou_thr: float = 0.3) -> list[Item]:
    out: list[Item] = []
    for ci, chain in enumerate(chains):
        cluster: list[Item] = []
        for fi in chain.frames:
            for d in (detections.get(fi) or {}).get("items", []):
                if len(d.get("box_2d", [])) != 4:
                    continue
                bpx = to_px(d["box_2d"], frames[fi].img_shape)
                abox = registration.box_to_anchor(chain.to_anchor[fi], bpx)
                P = chain.to_plane(fi, {"on_shelf": "shelf", "on_wall": "wall"}.get(d.get("mount"), "none"))
                dims = None
                if P is not None and not d.get("edge_cut"):
                    dims = scale.box_size_cm(P, bpx)
                ob = {"frame_idx": fi, "frame_ref": Path(frames[fi].path).name, "box_px": bpx,
                      "anchor_box": abox, "det": d, "dims": dims}
                same = [it for it in cluster if it.det["category"] == d["category"]
                        and registration.iou(it.anchor_box, abox) >= iou_thr
                        and all(o["frame_idx"] != fi for o in it.obs)]
                if same:
                    max(same, key=lambda it: registration.iou(it.anchor_box, abox)).obs.append(ob)
                else:
                    cluster.append(Item(ci, [ob]))
        out.extend(cluster)
    return out


def item_dimensions(item: Item) -> dict:
    ws = sorted(o["dims"][0] for o in item.obs if o["dims"])
    hs = sorted(o["dims"][1] for o in item.obs if o["dims"])
    if not ws:
        return {"w": None, "h": None, "d": None}
    mid = len(ws) // 2
    # depth is perpendicular to the measured plane: not observable from it
    return {"w": round(ws[mid], 1), "h": round(hs[mid], 1), "d": None}


def price_item(det: dict, country: str, cache_dir: Path, is_print: bool = False) -> dict:
    """Return {status, replacement_cost{low,high,source,url,retrieved_at}, reason}."""
    cur = CURRENCY.get(country, "USD")
    blank = {"low": None, "high": None, "source": "", "url": "", "retrieved_at": "", "currency": cur}
    if det["category"] in ("art", "portrait") and not is_print:
        return {"status": "needs_appraisal", "replacement_cost": blank,
                "reason": "art/portrait: original vs print not confirmed by policyholder"}
    query = det.get("brand_model") or f"{det.get('material', '')} {det['description']}".strip()
    if is_print:
        query = f"framed art print {det['description']}"
    prompt = (f"Find online shop product pages in country code {country} selling: {query}. "
              f"Return product pages with a listed price, not articles.")
    try:
        _, sources = gemini.grounded_search("items.price_search", prompt)
    except Exception as exc:
        return {"status": "range", "replacement_cost": blank, "reason": f"price search failed ({type(exc).__name__}): {str(exc)[:120]}"}
    offers = []
    for s in sources[:6]:
        page = fetch(s["url"], cache_dir)
        if not page:
            continue
        found = [a for a, c in _schema_offers(page.text) if c == cur and a > 0]
        if found:
            title = re.search(r"<title>(.*?)</title>", page.text, re.S)
            offers.append({"amount": min(found), "url": page.url, "retrieved_at": page.retrieved_at,
                           "title": (title.group(1).strip() if title else s["title"])[:120]})
        if len(offers) >= 3:
            break
    if not offers:
        return {"status": "range", "replacement_cost": blank,
                "reason": "no retailer page with a machine-readable price found; excluded from totals"}
    lo, hi = min(offers, key=lambda o: o["amount"]), max(offers, key=lambda o: o["amount"])
    exact = bool(det.get("brand_model")) and not is_print
    status = "priced" if exact else "range"
    rc = {"low": lo["amount"], "high": hi["amount"], "currency": cur,
          "source": "; ".join(o["title"] for o in offers), "url": lo["url"],
          "retrieved_at": lo["retrieved_at"], "all_sources": offers,
          "basis": "listed brand/model" if exact else f"comparable listings for '{query}'"}
    return {"status": status, "replacement_cost": rc, "reason": "" if exact or len(offers) > 1
            else "range from a single comparable listing"}
