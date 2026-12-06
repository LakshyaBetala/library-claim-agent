"""Live sweep server.

  GET  /                      phone UI
  POST /api/sweeps            start a sweep -> {id}
  POST /api/sweeps/{id}/frame full-resolution JPEG still (body), header X-Sweep-Ms -> capture QA
  WS   /ws/live/{id}          browser <-> Gemini Live (audio, low-res video, transcripts, tools)
  GET  /sweeps/{id}/...       packet, report and every saved frame (frame_refs resolve here)

Two lanes run during a sweep. The Live model hears and sees a 1 fps preview and talks.
Separately, full-resolution stills land on disk; a background worker reads spines off a
sample of them, identifies and prices legible titles (warming the cache the final packet
uses), and pushes the running inventory to the screen and to the agent.

Run: .venv/Scripts/python -m uvicorn app.server:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from google.genai import types

from pipeline import books as B, gemini, identify, pricing, scale, sweep as SW
from . import live_agent

ROOT = Path(__file__).resolve().parents[1]
SWEEPS = ROOT / "sweeps"
SWEEPS.mkdir(exist_ok=True)
log = logging.getLogger("live")
app = FastAPI()
app.mount("/static", StaticFiles(directory=ROOT / "app" / "static"), name="static")
POOL = ThreadPoolExecutor(8)

BLUR_MIN = 60.0          # Laplacian variance on a 960 px copy; below this text is unreadable
GLARE_MAX = 0.04         # share of blown-out pixels


class Sweep:
    def __init__(self, sid: str, device: str):
        self.id, self.dir = sid, SWEEPS / sid
        (self.dir / "frames").mkdir(parents=True, exist_ok=True)
        (self.dir / "cache").mkdir(exist_ok=True)
        self.started = time.time()
        self.session = {"id": sid, "captured_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                        "device": device[:160], "duration_s": 0, "country": "IN", "currency": "INR",
                        "corrections": [], "transcript": []}
        self.qa: list[dict] = []                  # recent frame checks
        self.markers_seen: set[int] = set()
        self.titles: dict[str, dict] = {}         # normalised spine text -> live inventory line
        self.unreadable_last = 0
        self.last_detect = 0.0
        self.busy = 0
        self.ended = False
        self.packet: dict | None = None
        self.notes: asyncio.Queue | None = None   # capture-QA / packet notes for the live model
        self.loop: asyncio.AbstractEventLoop | None = None
        self.lock = threading.Lock()
        self.save()

    def t(self) -> float:
        return round(time.time() - self.started, 2)

    def save(self):
        (self.dir / "session.json").write_text(json.dumps(self.session, indent=1), encoding="utf-8")

    def note(self, text: str):
        if self.loop and self.notes:
            self.loop.call_soon_threadsafe(self.notes.put_nowait, text)

    def inventory(self) -> dict:
        lines = sorted(self.titles.values(), key=lambda x: x["first_seen_s"])
        return {"type": "inventory", "spines_read": len(lines),
                "identified": sum(l["status"] == "identified" for l in lines),
                "unreadable_in_last_frame": self.unreadable_last, "markers_seen": sorted(self.markers_seen),
                "frames_saved": len(list((self.dir / "frames").glob("*.jpg"))),
                "recent_capture_problems": [q["problem"] for q in self.qa[-6:] if q.get("problem")],
                "lines": lines[-40:],
                "note": "live view of legible spines; the final count and measurements come after end_sweep"}


SESSIONS: dict[str, Sweep] = {}


@app.get("/")
def index():
    return FileResponse(ROOT / "app" / "static" / "index.html")


@app.post("/api/sweeps")
async def create(request: Request):
    sid = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    SESSIONS[sid] = Sweep(sid, request.headers.get("user-agent", ""))
    return {"id": sid}


@app.post("/api/sweeps/{sid}/frame")
async def frame(sid: str, request: Request):
    sw = SESSIONS.get(sid)
    if not sw or sw.ended:
        raise HTTPException(404)
    data = await request.body()
    if not data.startswith(b"\xff\xd8") or len(data) > 8_000_000:
        raise HTTPException(400, "JPEG only")
    ms = int(request.headers.get("x-sweep-ms") or (time.time() - sw.started) * 1000)
    path = sw.dir / "frames" / f"f_{ms:07d}.jpg"
    path.write_bytes(data)
    qa = await asyncio.get_running_loop().run_in_executor(POOL, check_frame, sw, path, ms / 1000)
    return qa


def check_frame(sw: Sweep, path: Path, t: float) -> dict:
    """Cheap per-frame checks; the expensive spine read runs on a sample (see live_read)."""
    img = cv2.imread(str(path))
    if img is None:
        return {"ok": False, "problem": "unreadable image"}
    small = cv2.resize(img, (960, int(960 * img.shape[0] / img.shape[1])))
    sharp = B.sharpness(small)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    glare = float((gray > 250).mean())
    markers = scale.detect_markers(img)
    sw.markers_seen.update(m.id for m in markers)
    problem = ""
    if sharp < BLUR_MIN:
        problem = "blurred: slow down"
    elif glare > GLARE_MAX:
        problem = "glare: tilt the phone a little"
    qa = {"t": t, "sharp": round(sharp, 1), "glare": round(glare, 3), "markers": [m.id for m in markers],
          "problem": problem}
    with sw.lock:
        sw.qa.append(qa)
        recent = sw.qa[-4:]
    # speak up only when a problem persists, not for one shaky frame
    if problem and len(recent) >= 3 and all(r["problem"] == problem for r in recent[-3:]):
        sw.note(f"[capture QA] last three frames {problem}. Tell them in a few words.")
    # read spines on a sample while the user is still sweeping: feeds the live inventory and
    # pre-pays most of the batch's model calls (they are cached by frame name)
    if not problem and time.time() - sw.last_detect > 1.2 and sw.busy < 3:
        sw.last_detect = time.time()
        with sw.lock:
            sw.busy += 1
        POOL.submit(live_read, sw, path, t)
    return qa


def live_read(sw: Sweep, path: Path, t: float):
    try:
        det = B.detect_spines(path, sw.dir / "cache")
        unreadable = 0
        for d in det.get("books", []):
            if d.get("legibility") == "unreadable":
                unreadable += 1
                continue
            key = " ".join((d.get("title") or d.get("spine_text") or "").lower().split())
            if len(key) < 3 or key in sw.titles:
                continue
            line = {"spine": d.get("spine_text", ""), "title": d.get("title", ""), "author": d.get("author", ""),
                    "status": "reading", "first_seen_s": t, "frame_ref": f"frames/{path.name}"}
            sw.titles[key] = line
            POOL.submit(live_identify, sw, d, line)
        sw.unreadable_last = unreadable
        small = [p for p in det.get("capture_problems", []) if "small" in p or "closer" in p or "glare" in p]
        if small:
            sw.note(f"[capture QA] spine reader says: {small[0]}. Relay in a few words if still relevant.")
        sw.note("__inventory__")
    except Exception as exc:
        log.warning("live read failed: %s", exc)
    finally:
        with sw.lock:
            sw.busy -= 1


def live_identify(sw: Sweep, det: dict, line: dict):
    ident = identify.identify(det, sw.dir / "cache")
    line.update(status=ident["status"], title=ident["title"] or line["title"], author=ident["author"] or line["author"])
    if ident["status"] == "identified":
        p = pricing.price_book(ident, sw.session["country"], sw.dir / "cache")
        rc = p["replacement_cost"]
        line["price"] = None if not rc else f"{rc['amount']:,.0f} {rc['currency']}"
        if p["needs_appraisal"]:
            line["status"] = "needs_appraisal"
    sw.note("__inventory__")


@app.websocket("/ws/live/{sid}")
async def live(ws: WebSocket, sid: str):
    """Browser <-> Gemini Live. The browser socket outlives any one Gemini session: a Live
    session is reconnected with its resumption handle on go_away or a dropped connection,
    so a long sweep or a network blip does not restart the conversation."""
    await ws.accept()
    sw = SESSIONS.get(sid)
    if not sw:
        await ws.close(code=4404)
        return
    sw.loop, sw.notes = asyncio.get_running_loop(), asyncio.Queue()
    inbox: asyncio.Queue = asyncio.Queue(maxsize=400)     # browser -> current Gemini session
    send_lock = asyncio.Lock()
    state = {"handle": None, "closed": False}

    async def send(msg: dict):
        async with send_lock:
            await ws.send_text(json.dumps(msg))

    async def from_browser():
        while True:
            m = json.loads(await ws.receive_text())
            if m.get("type") == "close":
                state["closed"] = True
                await inbox.put(m)
                return
            if inbox.full():           # a stalled session must not grow memory: drop oldest media
                with contextlib.suppress(asyncio.QueueEmpty):
                    inbox.get_nowait()
            await inbox.put(m)

    async def tool(fc, session):
        args = dict(fc.args or {})
        if fc.name == "set_locale":
            cc = args.get("country_code", "IN").upper()[:2]
            sw.session.update(country=cc, currency=pricing.CURRENCY.get(cc, args.get("currency", "")))
            res = {"ok": True, "country": cc, "currency": sw.session["currency"]}
        elif fc.name == "log_correction":
            c = {"t_s": sw.t(), "kind": args.get("kind", "other"), "text": args.get("text", "")}
            sw.session["corrections"].append(c)
            res = {"ok": True, "logged_at_s": c["t_s"]}
        elif fc.name == "get_inventory":
            inv = sw.inventory()
            res = {k: v for k, v in inv.items() if k != "lines"} | {
                "recent_titles": [l["title"] or l["spine"] for l in inv["lines"][-8:]]}
        elif fc.name == "end_sweep":
            res = {"ok": True, "message": "packet is being built; takes a few minutes"}
            if not sw.ended:
                sw.ended = True
                sw.session["duration_s"] = round(sw.t())
                asyncio.get_running_loop().run_in_executor(None, finish, sw)
        else:
            res = {"error": "unknown tool"}
        sw.save()
        await send({"type": "tool", "name": fc.name, "args": args, "result": res})
        if fc.name in ("log_correction", "set_locale"):
            await send(sw.inventory() | {"corrections": sw.session["corrections"], "locale": sw.session["country"]})
        await session.send_tool_response(function_responses=[types.FunctionResponse(id=fc.id, name=fc.name, response=res)])

    async def to_model(session):
        while True:
            m = await inbox.get()
            kind = m.get("type")
            if kind == "audio":
                await session.send_realtime_input(audio=types.Blob(data=base64.b64decode(m["data"]), mime_type="audio/pcm;rate=16000"))
            elif kind == "video":
                await session.send_realtime_input(video=types.Blob(data=base64.b64decode(m["data"]), mime_type="image/jpeg"))
            elif kind == "text":
                await session.send_client_content(turns=types.Content(role="user", parts=[types.Part(text=m["text"])]), turn_complete=True)
            elif kind == "close":
                return "closed"

    async def notes(session):
        last: dict[str, float] = {}
        while True:
            text = await sw.notes.get()
            if text == "__inventory__":
                await send(sw.inventory())
                continue
            if text.startswith("__progress__"):
                await send({"type": "progress", "text": text[13:]})
                continue
            key = text[:40]
            if time.time() - last.get(key, 0) < 10:      # never nag about the same thing
                continue
            last[key] = time.time()
            await send({"type": "qa", "text": text})
            await session.send_client_content(turns=types.Content(role="user", parts=[types.Part(text=text)]), turn_complete=True)

    async def from_model(session):
        pending = {"user": "", "agent": ""}
        while True:
            async for r in session.receive():
                if r.session_resumption_update and r.session_resumption_update.resumable and r.session_resumption_update.new_handle:
                    state["handle"] = r.session_resumption_update.new_handle
                if r.go_away:
                    return "go_away"                    # server is about to close: resume now
                if r.tool_call:
                    for fc in r.tool_call.function_calls or []:
                        asyncio.create_task(tool(fc, session))
                sc = r.server_content
                if not sc:
                    continue
                for who, tr in (("user", sc.input_transcription), ("agent", sc.output_transcription)):
                    if tr and tr.text:
                        pending[who] += tr.text
                        await send({"type": "transcript", "who": who, "text": pending[who], "final": False})
                if sc.model_turn:
                    for part in sc.model_turn.parts or []:
                        if part.inline_data and part.inline_data.data:
                            await send({"type": "audio", "data": base64.b64encode(part.inline_data.data).decode()})
                if sc.interrupted:
                    await send({"type": "interrupted"})
                if sc.turn_complete:
                    for who in ("user", "agent"):
                        if pending[who].strip():
                            sw.session["transcript"].append({"t_s": sw.t(), "who": who, "text": pending[who].strip()})
                            await send({"type": "transcript", "who": who, "text": pending[who], "final": True})
                        pending[who] = ""
                    sw.save()

    reader = asyncio.create_task(from_browser())
    attempts = 0
    try:
        while not state["closed"] and not reader.done():
            try:
                async with gemini.client().aio.live.connect(model=live_agent.LIVE_MODEL,
                                                            config=live_agent.config(state["handle"])) as session:
                    await send({"type": "ready", "model": live_agent.LIVE_MODEL, "resumed": bool(state["handle"])})
                    attempts = 0
                    tasks = [asyncio.create_task(c(session)) for c in (to_model, notes, from_model)]
                    done, rest = await asyncio.wait(tasks + [reader], return_when=asyncio.FIRST_COMPLETED)
                    for t in rest:
                        if t is not reader:
                            t.cancel()
                    for t in done:
                        if t is not reader and t.exception():
                            raise t.exception()
            except WebSocketDisconnect:
                break
            except Exception as exc:
                attempts += 1
                log.warning("live session dropped (%s), attempt %d", exc, attempts)
                if attempts >= 3 or not state["handle"]:
                    await send({"type": "error", "message": f"Live connection failed: {str(exc)[:200]}"})
                    break
                await send({"type": "progress", "text": "reconnecting the agent..."})
                await asyncio.sleep(1.0 * attempts)
    except WebSocketDisconnect:
        pass
    finally:
        reader.cancel()
        sw.save()


def finish(sw: Sweep):
    """Runs the batch pipeline after end_sweep and hands the summary back to the agent."""
    sw.save()
    try:
        p = SW.run(sw.dir, log=lambda m: sw.note(f"__progress__ {m}"))
        sw.packet = p
        t, r = p["totals"], p["room"]
        cur = t.get("currency") or ""
        summary = (f"[packet ready] books counted {t['book_count']}, identified {t['books_identified']}, "
                   f"unidentified {t['books_unidentified']}; books replacement {t['books_replacement_cost']:,.0f} {cur}, "
                   f"used {t['books_used_value']:,.0f} {cur}; other contents {t['items_replacement_cost_low']:,.0f} to "
                   f"{t['items_replacement_cost_high']:,.0f} {cur}; floor {r['floor_area_m2']} m2, walls {r['wall_area_m2']} m2, "
                   f"shelving {r['shelved_wall_area_m2']} m2; {len(p['review_queue'])} lines need review; "
                   f"{t['excluded_from_totals']} excluded from totals; independent audit found "
                   f"{len(p['audit']['disagreements'])} disagreements. Read this back briefly.")
        sw.note(summary)
        sw.note("__progress__ packet ready")
    except Exception as exc:
        log.exception("pipeline failed")
        sw.note(f"[packet failed] {exc}. Apologise and say a human will finish the packet from the saved frames.")


@app.get("/api/sweeps/{sid}")
def status(sid: str):
    sw = SESSIONS.get(sid)
    if not sw:
        raise HTTPException(404)
    return JSONResponse(sw.inventory() | {"ended": sw.ended, "packet_ready": sw.packet is not None})


@app.get("/sweeps/{sid}/{path:path}")
def sweep_file(sid: str, path: str):
    base = (SWEEPS / sid).resolve()
    f = (base / path).resolve()
    if base not in f.parents or not f.is_file():
        raise HTTPException(404)
    return FileResponse(f)
