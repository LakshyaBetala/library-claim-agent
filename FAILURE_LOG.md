# Failure log

Status: the measured failures below come from the offline synthetic tests and the
pricing checks against live retailer pages. Rows marked **(sweep)** are filled from the
recorded sweep's `claim_packet.json → run.stages` and `results.md`, and nothing else.

## Where it breaks

| # | failure | seen in | effect | mitigation in place / next |
|---|---|---|---|---|
| 1 | One view of one marker extrapolated across a 3.8 m wall | synthetic wall, marker ~35 px | wall width +2.9 % | plane fitted to every good view of the marker at once: +1.4 % (measured, pass 3) |
| 2 | Spines cut by the frame border counted as extra books | synthetic shelf | +7.4 % count before fix | overlap-over-smaller-box merge + absorb pass: +0.9 % |
| 3 | Open Library ISBN lists are mostly foreign editions | pricing by ISBN | ₹0, Hindi and Indonesian listings | price the same work by title + author, plain editions only |
| 4 | Spine shows publisher, never the printing | edition by publisher | ₹2,519 illustrated special edition chosen | no ISBN claimed for the copy; priced edition's ISBN is reported separately |
| 5 | Titles that differ only by a number | scorer, pricing | "Book 4" matched "Book 44" | numbers must agree exactly |
| 6 | Bookchor's only used copy of a common book was a collectible | God of Small Things: ₹9,478 "Almost New" 1997 US first printing vs ₹329 new | used value silently capped to ₹329 (= new), condition mislabelled | used listings dearer than new are skipped as a different edition; a cap that still happens is sent to review (pass 8). Measured: Bookchor has no used copy of the common editions, so it now falls back to AbeBooks, converted, capped and reviewed |
| 7 | US "new" median mixes hardbacks and paperbacks | AbeBooks | Thinking, Fast and Slow $33.44 vs ≈ $20 paperback list | softcover filter (`bi=s`): $22.04; the source label says when the filter had to be dropped; a median of fewer than 5 listings is sent to review (pass 8) |
| 8 | Free-standing furniture is off every marked plane | by design | no dimensions | blank + review line; no guessing |
| 9 | Gemini 3.8/3.5 Flash hung, 3.1 Pro returned 429 on this account | model probe | — | defaults to the models that answered |
| 10 | Live API cannot be tested without the project's own key | setup | — | key is the user's; offline tests cover everything else |
| 11 | Spine subtitles: a spine says "Ikigai", the Indian listing "Ikigai - The Japanese Secret..." | Bookswagon | only match left was a ₹1,432 International Edition | spaced dashes split the main title like colons: ₹797 in-stock Indian listing; "Ikigai for Teens" and "Sapiens - A Graphic History" still rejected (pass 8) |

## Cost and latency per sweep **(sweep)**

| stage | calls | total latency (s) | cost (USD) |
|---|---|---|---|
| books.detect | | | |
| items.detect | | | |
| room.corners | | | |
| price search (grounded) | | | |
| **total** | | | |

Packet ready after end_sweep: ___ s (bar: < 300 s). Model calls already paid during the
sweep by the live reader: ___ of ___.

## Recording day (9 Dec): failures found on the real phone, root cause, measured fix

These only appeared on a real phone over a real uplink; none of them showed in the offline tests.

| # | failure | root cause | measured fix |
|---|---|---|---|
| R1 | "Live connection closed" mid-sweep; packet built from 3 frames, 0 books | the phone POSTed a full-res still every 500 ms on a separate HTTP lane; on a weak uplink **502 of 505 uploads** were cut off (`ClientDisconnect`) and the backlog starved the voice WebSocket | stills now ride the live WebSocket (one 1280 px frame per second feeds both the agent and the pipeline); local end-to-end test: every frame saved and QA'd |
| R2 | packet never arrived (> 6 min) | item pricing made grounded-search and retailer calls with **no timeout**; one slow shop held the stage forever (thread dump: `pricing.fetch` / `grounded_search`) | 60 s model timeout, 12 s page timeout, 2 tries: same sweep's packet in **115 s** |
| R3 | free-tier key: every price "search failed (429)" | the AI Studio free tier caps Google Search grounding per day; it ran out mid-day | batch stages run on Vertex AI (`VERTEX_PROJECT`), live voice stays on the key; daily-quota 429s also cascade to `FALLBACK_MODELS` |
| R4 | sweep ended by itself at 2:00 | the prompt let the agent call `end_sweep` "when the room is covered"; the user saying "this is the entire shelf" ended it | `end_sweep` only on an explicit request; the End button also ends over HTTP so a dropped socket can't strand a sweep |
| R5 | "packet failed" after end | the pipeline read `session.json` while the live loop was rewriting it (empty file -> `JSONDecodeError`) | write-then-rename (`os.replace`) |
| R6 | phone kept running the old client after a fix | browser cached `index.html` | `Cache-Control: no-store` on the page, versioned script URL |

**Known accuracy issue, not fixed:** without printed markers (none were available for this room) frames can't be registered to each other, so a spine seen in two frames is counted twice. On a bench run with repeated shots of the same shelf the count was 86 against a true 31. The markers are what de-duplicates; without them sizes stay blank and go to review rather than being guessed.
| R7 | packet 415 s on a real-length sweep | every Vertex call to the preview vision model took 25-30 s and item pricing searched 73-89 times (one search per repeated sighting) | items searched once per distinct object; item detection, price search and (finally) spine reading on `gemini-3.5-flash-lite` (6.6 s vs 30 s per frame, same spines read on a test frame): cold bench 219 s |
| R8 | packet failed with JSONDecodeError / PermissionError | parallel workers read a cache file while another was writing it; on Windows `os.replace` also fails while a reader holds the file | `pipeline/fsutil.atomic_write`: write-then-rename with retry, keep the existing identical file |
| R9 | phone kept reconnecting; agent greeted again each time; switched to Spanish | the Tailscale Funnel tunnel dropped the phone's WebSocket every 30-60 s (server never closed it); each reconnect opened a fresh model session; speech-to-text labelled Indian-English speech as Spanish | served over HTTPS directly on the LAN (no tunnel); a reconnect now tells the new session not to greet; agent pinned to English; capture notes throttled to one per 20 s and never while the user is speaking; end-of-speech waits 1 s |

**Final recorded sweep** (`sweeps/20261209-173502-e54d`): 134 frames, 80 books counted vs 31 true, 22 identified and priced, 49 items, packet 375 s, cost about USD 0.3. Bars and reading notes: its `results.md`.
