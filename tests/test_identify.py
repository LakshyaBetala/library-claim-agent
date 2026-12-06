"""Cross-view title consensus (no network)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.identify import apply_consensus, view_consensus  # noqa: E402

R = lambda t, leg="clear": {"title": t, "legibility": leg}
IDENT = {"status": "identified", "title": "Sapiens", "id_confidence": 1.0, "evidence": "OL match"}


def test_agreeing_views_keep_confidence():
    c = view_consensus([R("Sapiens"), R("SAPIENS"), R("Sapiens", "partial")])
    assert c == {"views": 3, "agree": 3, "dissent": ""}
    assert apply_consensus(IDENT, c) is IDENT


def test_cut_view_is_not_a_dissent():
    assert view_consensus([R("The Alchemist"), R("Alchemist", "partial")])["dissent"] == ""


def test_a_different_title_in_another_view_sends_it_to_review():
    c = view_consensus([R("Sapiens"), R("Homo Deus"), R("", "unreadable")])
    assert c["views"] == 2 and c["dissent"]
    out = apply_consensus(IDENT, c)
    assert out["id_confidence"] < 0.9 and "views disagree" in out["review_reason"]
    # the dissent is always the view that was not used, whichever order the views came in
    assert view_consensus([R("Homo Deus"), R("Sapiens")], used="Sapiens")["dissent"] == "homo deus"


def test_single_view_and_unidentified_untouched():
    assert view_consensus([R("Sapiens")])["dissent"] == ""
    u = {"status": "unidentified", "id_confidence": 0.0, "evidence": ""}
    assert apply_consensus(u, {"views": 2, "agree": 1, "dissent": "x"}) is u
