# -*- coding: utf-8 -*-
"""eyes.py -- more eyes for MIKO v4 (David: one Daat, many eyes). Free search doors that answer from eran4,
because her old ones mostly do not (measured 04.12.2026: DDG closes the connection, Semantic Scholar says 429,
so a run started from 1-2 Wikipedia pages).

Each eye: fn(query, n) -> ([{"url", "title"}], error or None).  No key, no account, no personal data sent.
Vanilla: plain HTTP calls to public search APIs.  Novel: nothing here; the trust per eye is learned elsewhere
(Chochmah's seed:<source> arms) and Hod learns which of their roads fail.
"""
import json
import re
import urllib.parse
import urllib.request

UA = "Mozilla/5.0 (compatible; MikoSearchDoor/4.0; research crawler)"


def _get(url, timeout):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json, */*"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def openalex(query, n=5, timeout=8.0):
    """scholarly works (OpenAlex). Prefers a readable landing page over a PDF."""
    try:
        data = json.loads(_get("https://api.openalex.org/works?" + urllib.parse.urlencode(
            {"search": query, "per-page": n + 3, "select": "title,doi,primary_location,open_access"}), timeout))
        out = []
        for w in data.get("results") or []:
            loc = w.get("primary_location") or {}
            oa = w.get("open_access") or {}
            cands = [oa.get("oa_url") if oa.get("is_oa") else None, loc.get("landing_page_url"), w.get("doi")]
            url = next((u for u in cands if u and not u.lower().split("?")[0].endswith(".pdf")), None)
            if url:                              # an open copy first: her Hod learned that doi.org roads mostly fail
                out.append({"url": url, "title": w.get("title") or ""})
        return out[:n], None
    except Exception as e:
        return [], "%s: %s" % (type(e).__name__, str(e)[:120])


def arxiv(query, n=4, timeout=8.0):
    """arXiv abstracts (the abs page is clean HTML)."""
    try:
        words = re.findall(r"[A-Za-z0-9'-]{2,}", query)[:10]
        if len(words) < 2:
            return [], None
        ents = []
        for k in (6, 3):                       # all six words first; nothing found -> the first three
            xml = _get("http://export.arxiv.org/api/query?" + urllib.parse.urlencode(
                {"search_query": " AND ".join("all:" + w for w in words[:k]), "max_results": n,
                 "sortBy": "relevance"}), timeout)
            ents = re.findall(r"<entry>(.*?)</entry>", xml, flags=re.S)
            if ents or len(words) <= 3:
                break
        out = []
        for ent in ents:
            u = re.search(r"<id>(.*?)</id>", ent, flags=re.S)
            t = re.search(r"<title>(.*?)</title>", ent, flags=re.S)
            if u:
                out.append({"url": re.sub(r"v\d+$", "", u.group(1).strip()).replace("http://", "https://"),
                            "title": re.sub(r"\s+", " ", t.group(1)).strip() if t else ""})
        return out[:n], None
    except Exception as e:
        return [], "%s: %s" % (type(e).__name__, str(e)[:120])


def marginalia(query, n=6, timeout=8.0):
    """an independent small-web index (public shared key, may be busy)."""
    try:
        data = json.loads(_get("https://api.marginalia.nu/public/search/%s?count=%d"
                               % (urllib.parse.quote(query), n), timeout))
        return [{"url": r.get("url"), "title": r.get("title") or ""}
                for r in (data.get("results") or []) if r.get("url")][:n], None
    except Exception as e:
        return [], "%s: %s" % (type(e).__name__, str(e)[:120])


def wikipedia_more(query, lang="en", n=4, timeout=8.0):
    """more Wikipedia hits than the two tier-0 seeds (any of the words, ranked by the wiki's own search)."""
    try:
        data = json.loads(_get("https://%s.wikipedia.org/w/api.php?" % lang + urllib.parse.urlencode(
            {"action": "query", "list": "search", "srsearch": query, "srlimit": n, "format": "json"}), timeout))
        return [{"url": "https://%s.wikipedia.org/wiki/%s" % (lang, urllib.parse.quote(h["title"].replace(" ", "_"))),
                 "title": h["title"]} for h in (data.get("query", {}).get("search") or [])
                if ":" not in h.get("title", ":")][:n], None
    except Exception as e:
        return [], "%s: %s" % (type(e).__name__, str(e)[:120])


# marginalia timed out from eran4 on every call (04.12.2026): kept in the file, not in the list
EYES = {"openalex": openalex, "arxiv": arxiv}


def on_topic(question, title, need=2):
    """a hit stays only if its title shares `need` different words with the question (one word let
    'ripples' in the Perseus galaxy cluster in for a question about sharp-wave ripples, 05.12.2026)."""
    from .cells import tokens
    q = set(tokens(question, 40))
    return len(q & set(tokens(title, 40))) >= min(need, max(len(q), 1))

if __name__ == "__main__":
    import sys
    import time
    q = " ".join(sys.argv[1:]) or "grid cells entorhinal cortex hexagonal firing Moser"
    for name, fn in list(EYES.items()) + [("wikipedia_more", wikipedia_more)]:
        t = time.time()
        res, err = fn(q)
        print("%-14s %d hits in %.1f s  err=%s" % (name, len(res), time.time() - t, err))
        for r in res[:3]:
            print("    ", r["url"][:90], "|", r["title"][:60])
