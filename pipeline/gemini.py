"""Thin wrapper around google-genai for the batch stages.

Every call is logged to the sweep's stage ledger (model, latency, tokens, estimated cost)
so the failure log can report cost per sweep and latency per stage from real numbers.
"""
from __future__ import annotations

import json
import os
import subprocess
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
# Item detection and the item-price search only need objects and shop links, not careful reading;
# a lite model answers ~8x faster, which keeps the packet under the 5-minute bar.
ITEMS_MODEL = os.getenv("ITEMS_MODEL", VISION_MODEL)

# USD per 1M tokens (input, output). Used only for the cost report; edit if pricing changes.
PRICE_PER_M = {
    "default": (0.50, 3.00),
}

_client: genai.Client | None = None
_lock = threading.Lock()
LEDGER: list[dict[str, Any]] = []


_live_client: genai.Client | None = None
_client_born = 0.0


def live_client() -> genai.Client:
    """AI Studio key, used only for the Live voice session."""
    global _live_client
    with _lock:
        if _live_client is None:
            key = os.getenv("GOOGLE_API_KEY")
            if not key:
                raise RuntimeError("GOOGLE_API_KEY is not set. Copy .env.example to .env and fill it in.")
            # v1beta: newer AI Studio keys default to v1, where Live and preview models 404
            _live_client = genai.Client(api_key=key, http_options={"api_version": "v1beta"})
        return _live_client


def client() -> genai.Client:
    """Batch stages. With VERTEX_PROJECT set they run on Vertex AI (billed to that project,
    signed in with the local gcloud user); otherwise on the AI Studio key, whose free tier
    caps grounded search per day."""
    global _client, _client_born
    project = os.getenv("VERTEX_PROJECT")
    if not project:
        return live_client()
    with _lock:
        if _client is None or time.time() - _client_born > 45 * 60:  # gcloud tokens last 60 min
            from google.oauth2.credentials import Credentials
            gcloud = os.getenv("GCLOUD_BIN", "gcloud")
            token = subprocess.run([gcloud, "auth", "print-access-token"], capture_output=True,
                                   text=True, check=True).stdout.strip()
            _client = genai.Client(vertexai=True, project=project,
                                   location=os.getenv("VERTEX_LOCATION", "global"),
                                   credentials=Credentials(token),
                                   http_options={"timeout": 60_000})  # ms; a hung call must fail, not stall the packet
            _client_born = time.time()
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
    for m in _cascade(model):
        for attempt in range(retries):
            started = time.monotonic()
            try:
                resp = cl.models.generate_content(model=m, contents=parts, config=cfg)
                _record(stage, m, started, resp)
                return json.loads(resp.text)
            except Exception as exc:  # network, quota, malformed JSON
                last = exc
                if _is_daily_quota(exc):
                    break               # this model's free-tier day is used up: try the next one
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"{stage}: model call failed after {retries} attempts: {last}")


# Free-tier quotas are per model per day, so a 429 on one model says nothing about the next.
FALLBACK_MODELS = [m.strip() for m in os.getenv("FALLBACK_MODELS", "").split(",") if m.strip()]


def _cascade(model: str) -> list[str]:
    return [model] + [m for m in FALLBACK_MODELS if m != model]


def _is_daily_quota(exc: Exception) -> bool:
    s = str(exc)
    return "429" in s and "PerDay" in s


def grounded_search(stage: str, prompt: str, model: str | None = None) -> tuple[str, list[dict[str, str]]]:
    """Ask a model with Google Search grounding. Returns (text, [{title, url}]).

    The text is never trusted for numbers: callers must fetch the returned URLs and
    verify any price on the page itself (see pricing.verify_price_on_page).
    """
    model = model or SEARCH_MODEL
    cfg = types.GenerateContentConfig(tools=[types.Tool(google_search=types.GoogleSearch())], temperature=0.0)
    chain = _cascade(model)
    for m in chain:
        started = time.monotonic()
        try:
            resp = client().models.generate_content(model=m, contents=prompt, config=cfg)
            _record(stage, m, started, resp)
            break
        except Exception as exc:
            if not _is_daily_quota(exc) or m == chain[-1]:
                raise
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
