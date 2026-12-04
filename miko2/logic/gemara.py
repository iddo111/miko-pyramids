# -*- coding: utf-8 -*-
"""The logic school — Gemara pipeline (spec §5).

One tractate from Sefaria's public API -> discourse-marker self-labels ->
training pairs. The Gemara labels its own moves: מיתיבי is an objection
from a source, תיקו is 'unresolved', 'אמר רב X אמר רב Y' is a provenance
chain. No human annotation; the text carries its labels.

It teaches the FORM (challenge, answer, proof, rejection, provenance) —
not halakha. Davidson translation is CC-BY-NC; the Aramaic/Hebrew original
is public domain. We fetch the Hebrew/Aramaic only.

Resumable: each fetched daf is cached to disk; a re-run reads the cache
and never re-downloads (AUTOSAVE law, applied to the pipeline).

Usage:
    PYTHONIOENCODING=utf-8 python -m miko2.logic.gemara Berakhot \
        --out miko2/logic/data/gemara
"""
import json
import os
import re
import sys
import time
import urllib.request
import urllib.parse

from .gates import extract_provenance
from .normalize import NIQQUD_RE

API = "https://www.sefaria.org/api/texts/%s?context=0&pad=0"
UA = "miko2-logic-school/1.0 (public-domain Talmud study; polite)"
TAG_RE = re.compile(r"<[^>]+>")

# Marker -> discourse-function self-label. Order matters: "לא קשיא" must be
# tried before bare "קשיא".
MARKERS = [
    ("לא קשיא", "resolution_no_difficulty"),
    ("מיתיבי", "objection_from_source"),
    ("איתיביה", "objection_against_him"),
    ("תיובתא", "conclusive_refutation"),
    ("איבעיא להו", "open_question"),
    ("תא שמע", "come_and_hear_proof"),
    ("תיקו", "unresolved"),
    ("תירוץ", "resolution"),
    ("מתרץ", "resolution"),
    ("קשיא", "difficulty"),
]


def _strip(text):
    t = TAG_RE.sub("", text)
    return NIQQUD_RE.sub("", t).strip()


def fetch_daf(ref, cache_dir, delay=0.4):
    """One daf (e.g. 'Berakhot 2a'), cached to disk; resume-safe."""
    os.makedirs(cache_dir, exist_ok=True)
    safe = ref.replace(" ", "_") + ".json"
    path = os.path.join(cache_dir, safe)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    url = API % urllib.parse.quote(ref)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)  # atomic — never a half-written daf
    time.sleep(delay)
    return data


def daf_refs(tractate, start_daf=2, end_daf=None):
    """Bavli dapim: 2a,2b,3a,3b... Berakhot ends at 64a. Without an index
    call we probe forward until two consecutive 404-ish empties."""
    daf = start_daf
    side = "a"
    while end_daf is None or daf <= end_daf:
        yield "%s %d%s" % (tractate, daf, side)
        if side == "a":
            side = "b"
        else:
            side = "a"
            daf += 1


def parse_tractate(tractate, out_dir, max_daf=None):
    """Fetch + parse one tractate. Returns (counts, n_pairs, paths)."""
    cache_dir = os.path.join(out_dir, "cache_" + tractate.lower())
    pairs_path = os.path.join(out_dir, tractate.lower() + "_pairs.jsonl")
    counts = {}
    n_segments = 0
    n_pairs = 0
    dafs_done = []
    with open(pairs_path + ".tmp", "w", encoding="utf-8") as out:
        for ref in daf_refs(tractate, end_daf=max_daf):
            try:
                data = fetch_daf(ref, cache_dir)
            except Exception as e:
                # a daf that does not exist = end of tractate (2b, 64b)
                if dafs_done:
                    break
                raise RuntimeError("first daf failed for %s: %s"
                                   % (tractate, e))
            segments = data.get("he") or []
            if isinstance(segments, str):
                segments = [segments]
            if not segments:
                if dafs_done:
                    break
                raise RuntimeError("empty first daf for %s" % tractate)
            dafs_done.append(ref)
            prev_text = ""
            for i, seg in enumerate(segments):
                text = _strip(seg)
                if not text:
                    continue
                n_segments += 1
                seg_ref = "%s:%d" % (ref, i + 1)
                first_move = None
                for marker, label in MARKERS:
                    hits = re.findall(r"(?<!\w)%s(?!\w)" % re.escape(marker),
                                      text)
                    if not hits:
                        continue
                    counts[marker] = counts.get(marker, 0) + len(hits)
                    if first_move is None:
                        first_move = (marker, label, len(hits))
                if first_move:  # one move per segment ("לא קשיא" > "קשיא")
                    marker, label, n = first_move
                    pair = {"tractate": tractate, "ref": seg_ref,
                            "kind": "marker", "marker": marker,
                            "label": label, "occurrences": n,
                            "context": prev_text, "text": text}
                    out.write(json.dumps(pair, ensure_ascii=False) + "\n")
                    n_pairs += 1
                chain = extract_provenance(text)
                if len(chain) >= 2:
                    pair = {"tractate": tractate, "ref": seg_ref,
                            "kind": "provenance", "label": "provenance_chain",
                            "chain": chain, "text": text}
                    out.write(json.dumps(pair, ensure_ascii=False) + "\n")
                    n_pairs += 1
                    counts["<provenance_chains>"] = \
                        counts.get("<provenance_chains>", 0) + 1
                prev_text = text
    final = pairs_path
    os.replace(pairs_path + ".tmp", final)
    counts_path = os.path.join(out_dir, tractate.lower() + "_marker_counts.json")
    summary = {"tractate": tractate, "dapim": len(dafs_done),
               "first_daf": dafs_done[0] if dafs_done else None,
               "last_daf": dafs_done[-1] if dafs_done else None,
               "segments": n_segments, "training_pairs": n_pairs,
               "marker_counts": counts}
    with open(counts_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary, final, counts_path


def main(argv):
    tractate = argv[1] if len(argv) > 1 else "Berakhot"
    out_dir = "miko2/logic/data/gemara"
    if "--out" in argv:
        out_dir = argv[argv.index("--out") + 1]
    max_daf = None
    if "--max-daf" in argv:
        max_daf = int(argv[argv.index("--max-daf") + 1])
    os.makedirs(out_dir, exist_ok=True)
    summary, pairs_path, counts_path = parse_tractate(tractate, out_dir,
                                                      max_daf)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("pairs:  %s" % pairs_path)
    print("counts: %s" % counts_path)


if __name__ == "__main__":
    main(sys.argv)
