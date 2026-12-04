# -*- coding: utf-8 -*-
"""Gemara pipeline tests. Offline: unit tests use synthetic vocalized text;
artifact tests read the committed Berakhot parse (data/gemara/)."""
import json
import os

import pytest

from miko2.logic.gemara import MARKERS, _strip, fetch_daf

DATA = os.path.normpath(os.path.join(os.path.dirname(__file__), "..",
                                     "data", "gemara"))


# ------------------------------------------------------- unit (offline)

def test_strip_removes_niqqud_and_tags():
    assert _strip("<b>מִיתִיבֵי</b> אָמַר") == "מיתיבי אמר"


def test_marker_word_boundaries():
    import re
    # מתיקות must NOT count as תיקו
    rx = [m for m, _ in MARKERS if m == "תיקו"][0]
    pat = r"(?<!\w)%s(?!\w)" % re.escape(rx)
    assert not re.findall(pat, "מתיקותא דשמיא")
    assert re.findall(pat, "תיקו")
    # לא קשיא counts separately from קשיא
    text = "לא קשיא"
    assert re.findall(r"(?<!\w)לא קשיא(?!\w)", text)


def test_fetch_daf_reads_cache_without_network(tmp_path):
    cache = str(tmp_path)
    ref = "Berakhot 999z"
    path = os.path.join(cache, ref.replace(" ", "_") + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"he": ["cached segment"]}, f)
    # if this touched the network it would raise (the daf does not exist)
    data = fetch_daf(ref, cache, delay=0)
    assert data["he"] == ["cached segment"]


# ------------------------------------------------------- artifacts (the proof)

def test_berakhot_counts_artifact():
    with open(os.path.join(DATA, "berakhot_marker_counts.json"),
              encoding="utf-8") as f:
        s = json.load(f)
    assert s["tractate"] == "Berakhot"
    assert s["first_daf"] == "Berakhot 2a" and s["last_daf"] == "Berakhot 64a"
    assert s["dapim"] == 125
    assert s["segments"] > 2000
    counts = s["marker_counts"]
    for marker, _ in MARKERS:
        if marker == "תירוץ":
            continue  # modern spelling; Berakhot uses מתרץ
        assert counts.get(marker, 0) >= 1, "marker %r missing" % marker
    assert counts["<provenance_chains>"] > 50


def test_berakhot_pairs_wellformed():
    path = os.path.join(DATA, "berakhot_pairs.jsonl")
    labels = {label for _, label in MARKERS} | {"provenance_chain"}
    n = 0
    with open(path, encoding="utf-8", errors="strict") as f:
        for line in f:
            p = json.loads(line)
            assert p["tractate"] == "Berakhot"
            assert p["label"] in labels
            assert p["ref"].startswith("Berakhot ")
            assert p["text"].strip()
            if p["kind"] == "marker":
                assert p["marker"] in p["text"]
            else:
                assert len(p["chain"]) >= 2
            n += 1
    assert n > 200
