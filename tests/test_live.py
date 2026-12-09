"""Live socket loop against a scripted fake Gemini Live session (no API key).

Session 1 transcribes, calls set_locale and log_correction, hands out a resumption handle,
then sends go_away. The server must reconnect with that handle, keep the browser socket
open, keep forwarding audio, and the correction must be stored with its timestamp.
"""
from __future__ import annotations

import asyncio
import base64
import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

import app.server as S  # noqa: E402


class FakeSession:
    def __init__(self, n, log):
        self.n, self.log, self.sent = n, log, []
        self.tool_responses = []

    async def send_realtime_input(self, **kw):
        self.sent.append(("realtime", list(kw)))

    async def send_client_content(self, **kw):
        self.sent.append(("content", kw["turns"].parts[0].text))

    async def send_tool_response(self, function_responses):
        self.tool_responses += [(r.name, r.response) for r in function_responses]

    async def receive(self):
        msg = lambda **kw: NS(**{"session_resumption_update": None, "go_away": None, "tool_call": None,
                                 "server_content": None, **kw})
        sc = lambda **kw: NS(**{"input_transcription": None, "output_transcription": None, "model_turn": None,
                                "interrupted": False, "turn_complete": False, **kw})
        if self.n == 1:
            yield msg(server_content=sc(output_transcription=NS(text="Hello, which country?")))
            yield msg(server_content=sc(turn_complete=True))
            await asyncio.sleep(0.3)
            yield msg(tool_call=NS(function_calls=[
                NS(id="1", name="set_locale", args={"country_code": "in", "currency": "INR"}),
                NS(id="2", name="log_correction", args={"kind": "item_is_print", "text": "that portrait is a print"})]))
            await asyncio.sleep(0.3)
            yield msg(session_resumption_update=NS(resumable=True, new_handle="H1"))
            yield msg(go_away=NS(time_left="5s"))
        else:
            yield msg(server_content=sc(output_transcription=NS(text="Still here.")))
            yield msg(server_content=sc(turn_complete=True))
            await asyncio.sleep(5)


def fake_client(log):
    @asynccontextmanager
    async def connect(model, config):
        log.append(("connect", config.session_resumption.handle))
        s = FakeSession(len([x for x in log if x[0] == "connect"]), log)
        log.append(("session", s))
        yield s
    return NS(aio=NS(live=NS(connect=connect)))


def test_live_resume_and_tools():
    log = []
    real_client = S.gemini.live_client
    S.gemini.live_client = lambda: fake_client(log)
    try:
        _run(log)
    finally:
        S.gemini.live_client = real_client  # a leaked fake broke the packet test's item pricing


def _run(log):
    c = TestClient(S.app)
    sid = c.post("/api/sweeps").json()["id"]
    msgs = []
    with c.websocket_connect(f"/ws/live/{sid}") as ws:
        deadline = time.time() + 8
        while time.time() < deadline:
            m = json.loads(ws.receive_text())
            msgs.append(m)
            if m["type"] == "ready" and m.get("resumed"):
                ws.send_text(json.dumps({"type": "audio", "data": base64.b64encode(b"\0\0" * 160).decode()}))
            if m["type"] == "transcript" and m["text"] == "Still here." and m["final"]:
                break
        time.sleep(0.3)
        ws.send_text(json.dumps({"type": "close"}))
    connects = [x[1] for x in log if x[0] == "connect"]
    sessions = [x[1] for x in log if x[0] == "session"]
    sw = S.SESSIONS[sid]
    print("connects", connects, "| tool responses", sessions[0].tool_responses,
          "| corrections", sw.session["corrections"], "| s2 sent", sessions[1].sent[:3])
    assert connects == [None, "H1"], "did not resume with the handle"
    assert any(m["type"] == "ready" and m.get("resumed") for m in msgs)
    assert sw.session["country"] == "IN" and sw.session["currency"] == "INR"
    assert sw.session["corrections"][0]["kind"] == "item_is_print" and sw.session["corrections"][0]["t_s"] > 0
    assert {n for n, _ in sessions[0].tool_responses} == {"set_locale", "log_correction"}
    assert ("realtime", ["audio"]) in sessions[1].sent, "audio not forwarded after resume"
    assert any(t["text"] == "Hello, which country?" for t in sw.session["transcript"])


if __name__ == "__main__":
    test_live_resume_and_tools(); print("ok")
