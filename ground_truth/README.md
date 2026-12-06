# Ground truth (filled by hand, before tuning anything)

- `books.csv` one row per physical book, left to right per shelf. `legible` = yes if you can
  read the title on the spine from where the camera was. Fill `height_cm`/`thickness_cm` for
  at least 20 books, measured with a ruler (spine height, spine thickness).
- `prices.csv` 15 hand checks. `kind` = new or used. Same source type as the packet
  (Bookswagon for new, Bookchor for used in India) so the comparison is like for like.
- `items.csv` every non-book object you would claim for.
- `room.json` tape-measured length, width, ceiling height and the true book count.

Score a sweep: `.venv/Scripts/python eval/score.py sweeps/<id>` writes `sweeps/<id>/results.md`.
