# Architecture

```
 phone (browser, HTTPS on the LAN)
  └─ one WebSocket /ws/live, reconnects into the same sweep if dropped
       ├─ mic PCM16 16 kHz ─────────────────────► Gemini Live ── voice, capture direction
       ├─ 1 fps 1280 px frame ──┬───────────────►   (AI Studio key)  tools: set_locale,
       │                        │                     log_correction(t), get_inventory, end_sweep
       │                        └─► frames/f_<ms>.jpg   (saved off the socket's read loop, so a
       │                              │                  slow frame can never stall keepalives)
       │                              ├─ QA pool: blur (Laplacian), glare, markers seen
       │                              └─ live reader (sample, after the locale is set):
       │                                 spine read → Open Library → price → on-screen inventory
       ◄── capture hints (≤ 1 per 20 s, never while the user talks), inventory, packet summary

 End button (HTTP) or end_sweep tool ─► batch pipeline (pipeline/sweep.py), Vertex AI or AI Studio
   keyframes (sharpest per 0.6 s) → ArUco markers → SIFT/RANSAC chains (one per surface pan)
   → at most 24 detection frames, preferring ones the live reader already paid for
   ├─ books:  spine boxes + verbatim text (VISION) → merge across frames in anchor coords
   │          → identify (Open Library, strict title+author match; every other legible view
   │            of the same spine must agree, or it goes to review) → price (retailer pages)
   │          → dimensions on the shelf marker's plane
   ├─ items:  boxes + category/material/legible brand (VISION) → merge → dims if on a marked
   │          plane → price via grounded search, price read from the page's schema.org offer
   ├─ room:   wall corners pointed by SPATIAL model → distances on the wall marker's plane
   ├─ packet: totals and review queue computed in code → claim_packet.json + report.html
   └─ audit:  independent re-check of the packet against the brief's rules (shares no code
              with the packet builder) → `audit` block, read back by the agent
```

**Metric scale.** A printed ArUco marker of measured size gives an exact homography from
image pixels to centimetres for the surface it is stuck to: one per bookcase front (IDs
0-19), one per wall (20-39). A pan across one surface is a chain of frame-to-frame
homographies (SIFT + RANSAC), so a marker seen once scales every frame in the pan, and the
same spine seen in five frames lands in one place and is counted once. Books are measured
only on a shelf marker's plane, walls only on a wall marker's plane. No model ever outputs
a size. Pans without a marker are still de-duplicated, but their sizes are left blank and
sent to review.

**Which model does what.** Models return boxes, verbatim text, categories and points.
Counting, matching, measuring, currency conversion, totals and the review queue are all
code. The live model never sees a price it did not get from `get_inventory` or the packet.

**Where prices come from.** Every amount is parsed from a page fetched during the run,
and its URL and fetch time are stored with it. India: Bookswagon (new: in-stock listing of
the same work, plain edition, the shop's own ranking) and Bookchor (used, "Good" grade).
US: AbeBooks (median of the 10 cheapest new, median of the cheapest used). Other markets
and items: grounded search finds candidate pages, and the price is read from the page's
schema.org offer, never from model text. If there is no local price, it is converted from
another market at ECB rates and labelled converted. If there is no price at all, it is
left blank and excluded from totals. Used value is capped at replacement. Rare, signed or
first-edition signals, and anything above the threshold (₹5,000 / $75), go to
`needs_appraisal` and are not auto-priced. Art is `needs_appraisal` unless the
policyholder says it is a print.

**Voice corrections are anchored in time.** `log_correction` stores the second it was
spoken. The batch maps that second to the frame, and "this one is a first edition" to the
book nearest the centre of that frame. "Skip this shelf" maps to the whole chain (bookcase)
the camera was on.

**Speed and cost.** The packet must be ready within 5 minutes of the walk. Spine reads done live
during the walk are cached by frame and reused; at most 24 frames go to vision after the walk;
each distinct object is price-searched once and the sourced price reused for its repeat
sightings; every network call has a timeout. The recorded sweep cost about USD 0.29 in batch
model calls. Timings per stage are in `claim_packet.json` → `run.stages` and in `FAILURE_LOG.md`.

**Without markers** (the recorded run) frames cannot be registered, so the same spine seen on
two passes is two books; only identical legible spine text across passes is merged
(`books.merge_across_chains`). Sizes and areas stay blank and go to review. This is the main
thing to fix next.
