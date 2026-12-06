"""Thin wrapper around google-genai for the batch stages.

Every call is logged to the sweep's stage ledger (model, latency, tokens, estimated cost)
so the failure log can report cost per sweep and latency per stage from real numbers.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

VISION_MODEL = os.getenv("VISION_MODEL", "gemini-3-flash-preview")
SPATIAL_MODEL = os.getenv("SPATIAL_MODEL", "gemini-robotics-er-2-preview")
SEARCH_MODEL = os.getenv("SEARCH_MODEL", "gemini-3-flash-preview")

# USD per 1M tokens (input, output). Used only for the cost report; edit if pricing changes.
PRICE_PER_M = {
    "default": (0.50, 3.00),
}

_client: genai.Client | None = None
_lock = threading.Lock()
LEDGER: list[dict[str, Any]] = []


def client() -> genai.Client:
    global _client
    with _lock:
        if _client is None:
            key = os.getenv("GOOGLE_API_KEY")
            if not key:
                raise RuntimeError("GOOGLE_API_KEY is not set. Copy .env.example to .env and fill it in.")
            _client = genai.Client(api_key=key)
        return _client


def _record(stage: str, model: str, started: float, resp: Any) -> None:
    usage = getattr(resp, "usage_metadata", None)
    tin = getattr(usage, "prompt_token_count", 0) or 0
    tout = (getattr(usage, "candidates_token_count", 0) or 0) + (getattr(usage, "thoughts_token_count", 0) or 0)
    pin, pout = PRICE_PER_M.get(model, PRICE_PER_M["default"])
    LEDGER.append({
        "stage": stage, "model": model, "latency_s": round(time.monotonic() - started, 2),
        "tokens_in": tin, "tokens_out": tout, "cost_usd": round(tin / 1e6 * pin + tout / 1e6 * pout, 6),
    })


def generate_json(stage: str, model: str, parts: list[Any], schema: dict | None = None,
                  temperature: float = 0.0, retries: int = 3) -> Any:
    """Call a model and parse a JSON answer. Raises after `retries` failures."""
    cfg = types.GenerateContentConfig(
        temperature=temperature,
        response_mime_type="application/json",
        response_json_schema=schema,
    )
    last: Exception | None = None
    cl = client()                       # a missing key fails at once, not after retries
    for attempt in range(retries):
        started = time.monotonic()
        try:
            resp = cl.models.generate_content(model=model, contents=parts, config=cfg)
            _record(stage, model, started, resp)
            return json.loads(resp.text)
        except Exception as exc:  # network, quota, malformed JSON
            last = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"{stage}: model call failed after {retries} attempts: {last}")


def grounded_search(stage: str, prompt: str, model: str | None = None) -> tuple[str, list[dict[str, str]]]:
    """Ask a model with Google Search grounding. Returns (text, [{title, url}]).

    The text is never trusted for numbers: callers must fetch the returned URLs and
    verify any price on the page itself (see pricing.verify_price_on_page).
    """
    model = model or SEARCH_MODEL
    started = time.monotonic()
    resp = client().models.generate_content(
        model=model, contents=prompt,
        config=types.GenerateContentConfig(tools=[types.Tool(google_search=types.GoogleSearch())], temperature=0.0),
    )
    _record(stage, model, started, resp)
    sources: list[dict[str, str]] = []
    for cand in resp.candidates or []:
        gm = getattr(cand, "grounding_metadata", None)
        for chunk in getattr(gm, "grounding_chunks", None) or []:
            web = getattr(chunk, "web", None)
            if web and web.uri:
                sources.append({"title": web.title or "", "url": web.uri})
    return resp.text or "", sources


def image_part(path: str | Path, mime: str = "image/jpeg") -> types.Part:
    return types.Part.from_bytes(data=Path(path).read_bytes(), mime_type=mime)


def ledger_summary() -> dict[str, Any]:
    by_stage: dict[str, dict[str, float]] = {}
    for row in LEDGER:
        s = by_stage.setdefault(row["stage"], {"calls": 0, "latency_s": 0.0, "cost_usd": 0.0})
        s["calls"] += 1
        s["latency_s"] += row["latency_s"]
        s["cost_usd"] += row["cost_usd"]
    return {"by_stage": by_stage, "total_cost_usd": round(sum(r["cost_usd"] for r in LEDGER), 4)}
