# Library claim agent

A live voice-and-camera agent that inventories a home library in one sweep and produces a
contents claim packet: every book counted from its spine, identified where the spine can be
read, measured in centimetres and priced at local market value with a source; every other
item classified and priced or ranged; and the room's floor, wall and shelved-wall areas.

`ARCHITECTURE.md` is the one-page design. `FAILURE_LOG.md` is what breaks, with cost and
latency. `TICKETS.md` is the test → fix log the work went through.

## Run it

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # Python 3.11
cp .env.example .env            # add GOOGLE_API_KEY (billing enabled)
.venv/Scripts/python tools/make_markers.py --shelves 4 --walls 4   # print markers.pdf at 100 %
# measure a printed black square with a ruler, put it in .env as MARKER_SIZE_CM
.venv/Scripts/python -m uvicorn app.server:app --host 0.0.0.0 --port 8000
cloudflared tunnel --url http://localhost:8000    # phone cameras need HTTPS; open the URL on the phone
```

Before sweeping: stick one marker (IDs 0-19) on the front edge of each bookcase, level with
the spines, and one marker (IDs 20-23) on each wall at chest height, clockwise. Then press
**Start sweep** and talk to the agent.

Outputs land in `sweeps/<id>/`: `claim_packet.json`, `report.html`, `frames/` (every
`frame_ref` points here) and `cache/` (every model answer and fetched page, so a re-run is
free and auditable).

Re-run the batch on a saved sweep: `.venv/Scripts/python -m pipeline.sweep sweeps/<id>`.
Run it on a phone video instead: `tools/video_to_sweep.py room.mp4`.
Score against hand-collected ground truth: `eval/score.py sweeps/<id>` (templates in `ground_truth/`).
Audit a packet against the brief's rules: `.venv/Scripts/python -m pipeline.audit sweeps/<id>`
(also runs on every packet; the result is in `claim_packet.json` → `audit` and at the foot of the report).
Check the key and models on one photo before sweeping: `tools/smoke_models.py shelf.jpg wall.jpg`.

## The test space, and what it does not cover

The brief asks for 60+ books across 2 shelving units. The only shelving in my home is one
wall cabinet with 31 books (3 with no readable cover, 6 small diaries), so the recorded sweep
is that room: 17 x 12 x 9 ft by tape, 31 books, 9 non-book items. I had no printer for the
markers that day, so the agent was told "no markers": sizes are left blank and sent to review
instead of being guessed, and the room bars are scored against the tape anyway. The design does
not depend on room size; I'm happy to run it on any shelf in the review call.

Batch stages can run on Vertex AI (`VERTEX_PROJECT` in `.env`, signed in with the local
`gcloud` user); the live voice session stays on `GOOGLE_API_KEY`. The free AI Studio tier ran
out of grounded searches on recording day, which is why (see `FAILURE_LOG.md`, R3).

## Tests

```bash
.venv/Scripts/python -m pytest tests -q
```

The offline tests render synthetic shelves and walls with known sizes, "film" them with a
panning perspective camera and replace the vision model with a perfect detector. That
isolates everything this repo computes itself (scale, registration, de-duplication,
dimensions, shelf run, wall size, totals, review queue, scorer) from model quality, which
is measured on the real sweep. `test_packet.py` also plants nine kinds of defect in a copy
of the packet (a total off by ₹500, a guessed title on an unreadable spine, a price with no
URL, a missing frame, used above new, a foreign currency without the label, art priced
without the "it's a print" answer, an appraisal book priced abroad, a dropped review line)
and requires the auditor to catch every one.

## What came from the reference, and what didn't

Kept: the Gemini Live WebSocket loop shape (browser ⇄ FastAPI ⇄ `aio.live.connect`, PCM16
16 kHz up, 24 kHz down, input/output transcription, tool calls answered with
`send_tool_response`) and its two audio helpers in `app/static/app.js`.

Changed: the live model only talks and directs capture. Anything that becomes a number in
the packet is computed by the batch pipeline, which is new.

Discarded: the FNOL intake flow, policy lookup, the ADK graph, incident sketches and the
Next.js desk. None of them count, measure or price.

## Models and tools used

| job | model / service |
|---|---|
| voice + video conversation, capture direction | Gemini Live (`LIVE_MODEL`) |
| spine boxes and verbatim spine text, shelf units, non-book items | Gemini 3 Flash (`VISION_MODEL`) |
| pointing at wall corners | Gemini Robotics-ER (`SPATIAL_MODEL`) |
| finding retailer pages for items / other countries | Gemini with Google Search grounding |
| work identification | Open Library search API |
| prices | Bookswagon, Bookchor (India); AbeBooks (US); retailer pages' schema.org offers |
| currency conversion | Frankfurter (ECB reference rates) |
| scale, registration, measurement | OpenCV ArUco + SIFT/RANSAC homographies |

Written with Claude Code (Anthropic) as the AI coding assistant.
