# Improvement tickets

Working loop: test → check against the pass bars → ticket → fix → re-test. Each pass
records what was measured, what was wrong, and what changed. Offline tests use synthetic
scenes with known ground truth (`tests/test_geometry.py`, `tests/test_packet.py`), so the
measurement code is checked without an API key; model quality is checked on the real sweep.

## Pass 1 — 2026-12-06

Measured (synthetic shelf: 108 books, 4 m, perfect detector; synthetic wall 380 × 270 cm):

| check | before | after | bar |
|---|---|---|---|
| book count | 116 / 108 (+7.4 %) | 109 / 108 (+0.9 %) | ±5 % |
| spine height error, median | 0.6 % | 0.6 % | 15 % |
| spine thickness error, median / p90 | 4.3 % / 9.6 % | same | 15 % |
| shelf run | 344 cm vs 369 (−6.6 %) | 369.2 vs 368.7 | — |
| wall width / height | — | 390.9 / 272.3 (+2.9 % / +0.8 %) | 15 % |
| shelved wall area | 1.70 m² vs 1.22 (+40 %) | 1.31 (+8 %) | — |
| pricing, 8 real books IN | ₹0 / ₹1,607 / foreign editions | all in-print Indian editions | 25 % |

Fixed in this pass:
- **T-001** Duplicates from edge-cut spines. IoU treats a cut-off sliver as a different book.
  Merge now uses intersection-over-smaller-box per axis, ignores cut views for the merged box,
  and a second pass absorbs clusters never seen in the same frame. (`books.py`)
- **T-002** Shelf run lost the slivers between books. Gaps < 2 cm are bridged. (`room.py`)
- **T-003** Shelved area used corner extremes of axis-aligned boxes from tilted views.
  Now mid-line width extents and median height. (`room.py`)
- **T-004** Edition picker chose "latest edition by spine publisher" = a ₹2,519 illustrated
  special edition, and a German Penguin Verlag printing. A spine never shows the printing,
  so no ISBN is claimed for the copy; the publisher is reported as read. (`identify.py`)
- **T-005** Open Library's ISBN list is mostly foreign editions; pricing by those ISBNs gave
  ₹0, Hindi and Indonesian listings. Retailers are now searched by title + author, special /
  translated / illustrated editions are filtered out, in-stock listings ranked first in the
  shop's own order. AbeBooks new = median of the 10 cheapest new copies. (`pricing.py`)
- **T-006** Used value could exceed new (international AbeBooks listing converted to INR).
  Capped at replacement cost and marked `capped_at_replacement`. (`pricing.py`)
- **T-007** Shelf and wall markers in the same pan: a chain now keeps a plane per marker, and
  books are measured only on a shelf marker's plane, walls only on a wall marker's. (`registration.py`)

## Pass 2 — 2026-12-06

Built and tested: live server (T-008), marker sheet (T-009), scorer + ground-truth templates
(T-010), docs and packaging (T-011), video-to-sweep tool. Suite: 3 passed.

| check | result |
|---|---|
| server: create sweep, upload JPEG, QA | sharp frames pass; 3 blurred frames in a row → "blurred: slow down" note queued for the agent; non-JPEG 400 |
| server: `/sweeps/<id>/..%2F..%2F.env` | 404 (path traversal blocked) |
| server: live socket without a key | clean `error` message to the browser, no crash |
| markers.pdf | 8 pages; page renders detected at exactly 1.000× the requested size |
| scorer on synthetic packet | count 0.9 %, titles 27/27, confidently wrong 0, dims 20/20, prices 10/10, items 1/1 |

Fixed in this pass:
- **T-015** Titles differing only by a number matched each other ("Book 4" ≈ "Book 44" at 92).
  The same flaw would price volume 1 as volume 2. Numbers must now agree exactly in the scorer,
  `pricing._title_ok` and `identify`. Regression: 1984, Catch-22, 7 Habits still identify.
- **T-014** Budget: a 3-minute sweep is ~270 model calls, ~270 s at 8 workers. Workers raised to
  16; the live reader now reads a spine frame every 1.2 s during the sweep (up to 3 in flight),
  and the batch prefers frames already read live, so most calls are paid before end_sweep.
  Real numbers go in FAILURE_LOG after the sweep.

## Pass 3 — 2026-12-06

| check | before | after |
|---|---|---|
| synthetic wall width / height | +2.9 % / +0.8 % | +1.4 % / +1.0 % |
| noisy detector (σ 4 px, 10 % missed): count | 112 / 108 | 110 / 108 |
| noisy: books with h and t both within 15 % | 69 % | 90 % |
| US new price, Thinking Fast and Slow (paperback list ≈ $20) | $33.44 | $22.04 |

- **T-012** One view of one marker extrapolated across a 4 m wall. The plane is now fitted
  to every good view of the marker at once (corners mapped into the anchor frame).
- **T-018** (new, found by the noisy-detector test) Thin spines: 4 px of edge noise is 30 %
  of a 1.5 cm book. Two fixes: shared edges between touching neighbours are averaged over
  every view (`refine_thickness`), and box edges snap to the strongest vertical image edge
  within 0.6 % of the frame width (`snap_edges`). The model's 0-1000 box grid alone is
  ±10 % on a thin spine.
- **T-016** AbeBooks searches with `bi=s` (softcover), falling back to any binding.

## Pass 4 — 2026-12-06

| check | before | after |
|---|---|---|
| shelf with a stack of 12 flat books, noisy detector: count | 112 / 106 | 107 / 106 |
| flat books found / dims within 15 % | 12/12 / 10/12 | same |
| noisy detector count, 10 seeds | — | 0 % to +2.0 % (all within 5 %) |
| noisy detector dims within 15 %, 10 seeds | — | 83 % to 96 % |
| live socket: go_away mid-sweep | conversation lost | resumed with handle, audio still forwarded |

- **T-019** Greedy matching let one wrong pick block a neighbour's view and cascade along the
  shelf. Each frame is now assigned one-to-one, best pairs first.
- **T-020** Cut-off slivers at the frame border latched onto neighbours and created phantom
  books. Whole views are placed first; a cut view can only join a book seen whole elsewhere.
- **T-021** Flat books: edges snapped on the transposed image (thickness is vertical).
- **T-017 / T-022** Gemini Live audio+video sessions are short by default. Sliding-window
  context compression is on, and the server reconnects with the session-resumption handle
  on `go_away` or a dropped socket while the browser socket stays open. `tests/test_live.py`
  drives this against a scripted fake session.

Suite: 6 passed (geometry ×3, packet, scorer, live).

## Pass 5 — 2026-12-06

Checked the rendered report in a headless browser, not just the JSON.

| check | before | after |
|---|---|---|
| evidence beside each line | frame link only | 320 px crop of the spine or item, 109/109 written |
| review queue, 81 unreadable spines | 81 separate lines | one grouped line with the IDs |
| portrait priced as a print (spoken correction) | review line: `'SimpleNamespace' object has no attribute 'models'` | priced as a range, 800–1,500, counted |
| missing API key | 3 retries with backoff, then a stack trace | fails on the first call with the reason |

- **T-023** Crops per line, review queue grouped by reason. (`packet.py`)
- **T-024** `tools/smoke_models.py`: one photo through every model stage with latency and cost,
  to run before the real sweep.
- **T-026** (new, found by looking at the report) `test_live` replaced `gemini.client` with a
  fake and never put it back, so the packet test's real item-pricing call hit the fake and
  failed. The packet test also never stubbed item pricing, so the spoken "that is a print"
  correction was never checked end to end. Restored in `finally`; item pricing is stubbed and
  the test now asserts the correction reaches the portrait and its price reaches the totals.

## Pass 6 — 2026-12-06

Independent auditor (`pipeline/audit.py`), the brief's "second pass by an independent checker".
It reads only the packet and the files beside it and re-derives every rule from the brief:
contract fields, every `frame_ref` opens, totals add up from the lines, every amount has a
source, URL and date, foreign currency carries the converted label, used ≤ replacement,
unidentified books carry no title and no price, art is not priced unless the policyholder
said it is a print, and every unsure line is in the review queue.

| check | result |
|---|---|
| synthetic packet | 2,239 checks, 0 disagreements |
| nine planted defects (see README) | 9/9 caught |

The audit is written into the packet, shown at the foot of the report, and read back by the
live agent with the summary.

## Pass 7 — 2026-12-06

- **T-027** Identification used one view of each spine. A model that invents a plausible
  title from a blurred spine will match the catalogue and be confidently wrong, the error
  the brief penalises most. Every legible view of the same spine is now compared with the
  one used: a view reading a clearly different title cuts confidence by 30 %, which sends
  the line to review with both readings. A cut view reading part of the title is not a
  dissent. (`identify.view_consensus`, `tests/test_identify.py`)
- **T-028** (found in the pass 6 report) The second-country table priced a book that was
  sent to appraisal at home, and dropped the rarity flags and spoken notes when re-pricing.
  Appraisal books are no longer used as locale examples, flags travel with the rest, and
  the auditor checks both.

Suite: 11 passed (geometry ×3, packet ×2, identify ×4, scorer, live).

## Pass 8 — 2026-12-06

Re-priced the titles from T-013 against the live shops and read every line, not just the total.

| title (IN) | before | after |
|---|---|---|
| The God of Small Things, used | ₹9,478 collectible (1997 US first printing, "Almost New"), capped to ₹329 with no review line | collectible skipped; Bookchor has no used common edition, so AbeBooks converted, capped, **sent to review** |
| Ikigai, new | ₹1,432 International Edition (Indian listing rejected for its subtitle) | ₹797 in-stock Indian listing |
| Wings of Fire, used | AbeBooks converted, capped, not reviewed | same price, now reviewed (Bookchor lists it new only) |

- **T-013 / T-029** A used listing dearer than the new price of the same work is a different,
  collectible edition: skipped, next edition tried. (`pricing.bookchor_used`)
- **T-030** Retailer titles split on spaced dashes as well as colons, so the subtitle an Indian
  listing adds does not hide the plain edition. Spaced only: "Catch-22" stays whole.
- **T-031** FAILURE_LOG claimed two review rules that no code applied (capped used value; a
  US median of fewer than 5 listings). Both are now real and tested, and the log rows were
  rewritten to say what is measured. AbeBooks' source label no longer says "softcover" when
  the softcover filter had to be dropped.

Suite: 14 passed (adds `tests/test_pricing.py`, canned pages, no network).

## Open

- **T-025** Real sweep: run, score against ground truth, fill FAILURE_LOG cost/latency.
  Needs the API key, the printed markers and the tape-measured room.
- **T-014** Confirm on the real sweep that the packet lands within 5 minutes.
