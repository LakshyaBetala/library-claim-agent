# Library Claim Agent

[Architecture](ARCHITECTURE.md) · [Evaluation](eval/) · [Failure log](FAILURE_LOG.md) · [Recorded runs](sweeps/)

**A live voice-and-camera insurance agent that inventories a home library in one walk.**
The policyholder opens a page on their phone, talks to the agent, and pans across the room
once. The agent directs the capture while they walk, the inventory fills in on screen, and a
few minutes after the walk ends it produces a contents claim packet. Every book is counted from
its spine and priced at local market value with a source; every other object is classified and
priced or ranged; the room's areas are measured; and anything uncertain goes to a review queue.

> **Demo video (one unedited take):** https://drive.google.com/file/d/1Pidbn_NQgPW1vLaMw5gA5OxgCcYCWHv7/view
> **Packet from that take:** [`sweeps/20261209-173502-e54d/`](sweeps/20261209-173502-e54d/): `claim_packet.json`, `report.html`, the frames it cites, `results.md`

| Doc | What it holds |
|---|---|
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | one-page pipeline diagram, which model does what, metric scale, where prices come from |
| [`FAILURE_LOG.md`](FAILURE_LOG.md) | what broke, root cause and measured fix (including 9 failures found only on a real phone), cost and latency |
| [`ground_truth/`](ground_truth/) | hand-collected truth: book count, measured spines, tape-measured room, item list |
| [`TICKETS.md`](TICKETS.md) | the test → fix log the work went through |

---

## Results from the recorded walkthrough

The test room has **one wall cabinet with 31 books** (not the 60+ across two units the brief
asks for; it is all the shelving I have) and 9 other objects, 17 × 12 × 9 ft. I had **no printer
for the scale markers** on recording day, which matters a lot (see below).

| Measure | Result | Bar | |
|---|---|---|---|
| Book count | 80 vs 31 | within 5 % | **fail**: no markers, so repeated sightings are not merged |
| Books identified and priced | 22, each with a retailer URL and date | | |
| Non-book items found | 6 of 9 | ≥ 80 % | fail |
| Floor / wall area | left blank, sent to review | within 10 / 15 % | no scale without markers, by design no guess |
| Packet time after the walk | 375 s | < 300 s | fail (219 s on a cold bench replay) |
| Totals written by a model | none: computed in code, checked by an independent auditor | | pass |

**What this run shows.** The parts that do not depend on the scale markers work: a live
conversation that directs the capture, spines read and resolved to real works, prices pulled
from real retailer pages with their URL and date, an itemised packet, and a review queue instead
of guesses. The parts that do depend on the markers (counting each book once, sizes and room
areas) are where it falls short, and it needs real fine-tuning before it meets the bars. The
title score in `results.md` is also understated: only 9 of the 31 titles are in the hand-made
list, so real books outside it are scored as wrong.

**What I'd do next:** print the markers and re-run (de-duplication and every size depend on
them); add a no-marker fallback that merges spines by text plus left-to-right order on the shelf;
finish the title ground truth; and move the spine read back to the stronger model once the
packet time has headroom.

---

## Quick start (about 10 minutes)

Requirements: Python 3.11, a Gemini API key, a phone with a camera on the same Wi-Fi.

```bash
git clone https://github.com/LakshyaBetala/library-claim-agent
cd library-claim-agent
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt      # macOS/Linux: .venv/bin/pip
cp .env.example .env                                # then put your GOOGLE_API_KEY in .env
.venv/Scripts/python -m pytest tests -q             # 14 offline tests, no key needed
```

**Print the markers (recommended, it is what makes sizes and counts work).**
`.venv/Scripts/python tools/make_markers.py --shelves 4 --walls 4` writes `markers.pdf`. Print it
at 100 %, measure one black square with a ruler, and put that in `.env` as `MARKER_SIZE_CM`.
Stick a shelf marker (IDs 0-19) on the front edge of each bookcase at spine height, and a wall
marker (IDs 20-23) on each wall at chest height, clockwise.

**Serve it to the phone.** Phone browsers only allow the camera on HTTPS. The most reliable way
is HTTPS straight over your Wi-Fi (no tunnel), with a self-signed certificate:

```bash
openssl req -x509 -newkey rsa:2048 -nodes -days 7 -keyout .lan/key.pem -out .lan/cert.pem \
  -subj "/CN=<laptop-ip>" -addext "subjectAltName=IP:<laptop-ip>"
.venv/Scripts/python -m uvicorn app.server:app --host 0.0.0.0 --port 8443 \
  --ssl-keyfile .lan/key.pem --ssl-certfile .lan/cert.pem
```

Open `https://<laptop-ip>:8443` on the phone, accept the certificate warning (it is your own
laptop), press **Start sweep** and talk to the agent. On Windows, allow inbound TCP 8443 from the
local subnet if the network is marked Public. A tunnel (`cloudflared` or Tailscale Funnel to
port 8000) also works, but in my tests tunnels dropped the long-lived socket every 30-60 s;
the app reconnects without restarting the conversation, but direct Wi-Fi is smoother.

### Configuration (`.env`)

| Variable | Purpose |
|---|---|
| `GOOGLE_API_KEY` | AI Studio key; used for the live voice session (and for everything if no Vertex project is set) |
| `MARKER_SIZE_CM` | side of a printed marker's black square, as measured |
| `VERTEX_PROJECT`, `VERTEX_LOCATION`, `GCLOUD_BIN` | optional: run the batch stages on Vertex AI, signed in with your local `gcloud` user. The free AI Studio tier runs out of grounded searches within a day |
| `VISION_MODEL`, `ITEMS_MODEL`, `SEARCH_MODEL`, `SPATIAL_MODEL`, `LIVE_MODEL` | model per stage (the recorded run used `gemini-3.5-flash-lite` for vision, items and search) |
| `FALLBACK_MODELS` | models to try in order when one hits its daily free-tier quota |
| `PIPELINE_WORKERS`, `MAX_DETECT_FRAMES` | batch parallelism and the cap on frames sent to vision |

## What happens in a sweep

1. **Conversation first.** The agent greets the user, asks for the country and currency and waits
   for the answer. It says nothing about the camera until that is set.
2. **The walk.** One 1280 px frame per second goes over the live socket. It feeds the voice agent
   and is saved as evidence. A frame checker flags blur, glare and missing markers. A live reader
   samples frames, reads spines, resolves them on Open Library and prices them, so the on-screen
   inventory fills in during the walk. The agent gives short camera hints ("tilt up", "step
   closer") and records voice corrections with their timestamp ("skip that shelf", "it's a print").
3. **End sweep.** The user says so or presses End. The batch pipeline identifies, prices and
   measures, builds the packet, and an independent auditor re-checks it. The agent reads the
   summary back.

**Outputs** land in `sweeps/<id>/`: `claim_packet.json` (the brief's contract plus extra fields),
`report.html`, `frames/` (every `frame_ref` opens one), `crops/`, and `cache/` (every model
answer and fetched page, so a re-run is free and auditable).

| Command | What it does |
|---|---|
| `python -m pipeline.sweep sweeps/<id>` | re-run the batch on a saved sweep |
| `python eval/score.py sweeps/<id>` | score against `ground_truth/`, writes `results.md` |
| `python -m pipeline.audit sweeps/<id>` | audit a packet against the brief's rules |
| `python tools/video_to_sweep.py room.mp4` | run on a recorded phone video instead of a live sweep |
| `python tools/smoke_models.py shelf.jpg wall.jpg` | check the key and models on two photos |

## Tests

`pytest tests -q` runs 14 offline tests. They render synthetic shelves and walls of known size,
"film" them with a panning perspective camera, and replace the vision model with a perfect
detector. This isolates everything the repo computes itself (scale, registration, de-duplication,
dimensions, totals, review queue, scorer) from model quality, which is measured on the real
sweep. `test_packet.py` plants nine kinds of defect in a copy of a packet (a wrong total, a
guessed title on an unreadable spine, a price with no URL, a missing frame, used above new, an
unlabelled conversion, art priced without "it's a print", an appraisal book priced, a dropped
review line) and requires the auditor to catch every one.

## Repository map

```
app/            FastAPI server, live agent prompt and tools, phone client (static/)
pipeline/       batch stages: books, items, room, identify, pricing, packet, audit, registration, scale
eval/           scorer against ground truth
tools/          marker sheet, video-to-sweep, model smoke test
tests/          offline tests (synthetic shelves, planted packet defects, live-loop fake)
ground_truth/   hand-collected truth for the test room
sweeps/         the recorded sweep's packet, report and frames (others are git-ignored)
```

## Built on the reference

**Kept:** the Gemini Live WebSocket loop shape (browser ⇄ FastAPI ⇄ `aio.live.connect`, PCM16
16 kHz up, 24 kHz down, transcription both ways, tool calls answered with `send_tool_response`)
and its two audio helpers in `app/static/app.js`.
**Changed:** the live model only talks and directs capture. Anything that becomes a number in the
packet is computed by the batch pipeline, which is new.
**Discarded:** the FNOL intake flow, policy lookup, the ADK graph, incident sketches and the
Next.js desk. None of them count, measure or price.

## Models and services

| Job | Model / service |
|---|---|
| voice + video conversation, capture direction | Gemini Live (`LIVE_MODEL`) |
| spine boxes and verbatim spine text | Gemini Flash (`VISION_MODEL`; the recorded run used 3.5 Flash-Lite for speed) |
| non-book objects, item price search | Gemini 3.5 Flash-Lite (`ITEMS_MODEL`, `SEARCH_MODEL`) with Google Search grounding |
| pointing at wall corners | Gemini Robotics-ER (`SPATIAL_MODEL`) |
| work identification | Open Library search API |
| prices | Bookswagon, Bookchor (India); AbeBooks (US); retailer pages' schema.org offers |
| currency conversion | Frankfurter (ECB reference rates) |
| scale, registration, measurement | OpenCV ArUco + SIFT/RANSAC homographies |

Cost of the recorded sweep: about USD 0.30 in model calls. Written with Claude Code (Anthropic)
as the AI coding assistant.
