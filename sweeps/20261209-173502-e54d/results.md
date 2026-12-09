| Measure | Result | Bar | |
|---|---|---|---|
| Book count | 80 vs 31 (158.1%) | within 5 % | FAIL |
| Titles correct (legible spines) | 1/9 (11%) | ≥ 70 % | FAIL |
| Confidently wrong | 17/80 (21.2%); Physics; Physics; Physics; A Master of Djinn; The War of the Worlds | ≤ 3 % | FAIL |
| Spine dimensions (h and t) | 0/0 within 15 % (of 6 measured; unmatched 6) | within 15 % | no ground truth |
| Book prices | 0/0 within 25 % (of 0 hand-checked) | within 25 % | no ground truth |
| Non-book items found | 6/9 | ≥ 80 % | FAIL |
| Floor area | None vs 18.96 m² | within 10 % | no ground truth |
| Wall area (gross) | None vs 48.44 m² | within 15 % | no ground truth |
| Packet time after sweep | 375 s | < 5 min | FAIL |

**How to read this (written by hand, not by the scorer):**
- Ground truth covers all 31 books by count and the room by tape, but titles for only 9 spines (the 6 measured Std XI textbooks plus 3 read from a photo). So "titles correct" is out of 9, and real books on the shelf that are not in that list (e.g. *The War of the Worlds*, *A Master of Djinn*) are counted as "confidently wrong". Completing `books.csv` with every legible title is the first follow-up.
- No printed markers were available, so frames could not be registered: the count (80 vs 31) is the de-duplication failure described in `FAILURE_LOG.md`, and sizes and areas are blank by design rather than guessed.
- Packet time was 375 s on a 134-frame sweep (bar 300 s); the cold bench on a 151-keyframe replay was 219 s. Cause and fixes: `FAILURE_LOG.md` R7-R9.
