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
