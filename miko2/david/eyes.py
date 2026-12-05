# -*- coding: utf-8 -*-
"""eyes.py -- more eyes for MIKO v4 (David: one Daat, many eyes). Free search doors that answer from eran4,
because her old ones mostly do not (measured 04.12.2026: DDG closes the connection, Semantic Scholar says 429,
so a run started from 1-2 Wikipedia pages).

Each eye: fn(query, n) -> ([{"url", "title"}], error or None).  No key, no account, no personal data sent.
Vanilla: plain HTTP calls to public search APIs.  Novel: nothing here; the trust per eye is learned elsewhere
(Chochmah's seed:<source> arms) and Hod learns which of their roads fail.
"""
import hashlib
import html
import json
import os
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

UA ="Mozilla/5.0 (compatible; MikoSearchDoor/4.0; research crawler)"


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


# ---------------------------------------------------------------------- scholarly WORKS, one by one (05.12.2026)
# Before: an OpenAlex results page was read as ONE web page, so 25 unrelated abstracts became "the page's claims"
# ("Pyramid Power: A Reply to Commentaries (2010)" was a verified claim), and a paper's own page mostly
# answered 403. Now every paper is its own source: its abstract is the text, the index record says who ran it.
_OA_SELECT = ("id,doi,title,publication_year,type,cited_by_count,is_retracted,abstract_inverted_index,"
              "authorships,funders,primary_location")


def _oa_abstract(w):
    ai = w.get("abstract_inverted_index") or {}
    pos = sorted((i, wd) for wd, ix in ai.items() for i in ix)
    return " ".join(wd for _, wd in pos)


def _oa_record(w):
    """one OpenAlex work -> the plain record MIKO reads (text = the abstract; no fetch needed)."""
    loc = w.get("primary_location") or {}
    src = loc.get("source") or {}
    aus = w.get("authorships") or []
    url = w.get("doi") or loc.get("landing_page_url") or w.get("id") or ""
    insts = []
    for a in aus:
        for i in a.get("institutions") or []:
            nm = i.get("display_name")
            if nm and nm not in insts:
                insts.append(nm)
    ver = (loc.get("version") or "").lower()
    wtype = w.get("type") or ""
    return {"url": url, "title": (w.get("title") or "").strip(), "year": w.get("publication_year"),
            "abstract": _oa_abstract(w),
            "authors": [(a.get("author") or {}).get("display_name") for a in aus
                        if (a.get("author") or {}).get("display_name")][:6],
            "institutions": insts[:3],
            "funders": [f.get("display_name") for f in (w.get("funders") or []) if f.get("display_name")][:3],
            "type": wtype, "venue": src.get("display_name") or "", "cited_by": w.get("cited_by_count") or 0,
            "retracted": bool(w.get("is_retracted")),
            "preprint": bool(wtype in ("preprint", "posted-content") or ver == "submittedversion"
                             or (src.get("type") == "repository" and wtype != "article")),
            "oa_id": (w.get("id") or "").rsplit("/", 1)[-1], "src": "openalex",
            "open": bool(loc.get("is_oa")), "page": loc.get("landing_page_url") or ""}


# An index that says "out of budget" rests until it said it would. The note lives in the machine's temp folder
# (never in the committed state): the budget belongs to the network address, and the next cloud run has another.
_REST_FILE = os.path.join(tempfile.gettempdir(), "miko-paper-rest.json")
MIN_ABSTRACT_WORDS = 25


def resting(src):
    """seconds this index still rests (0 = open)."""
    try:
        with open(_REST_FILE, encoding="utf-8") as fh:
            return max(0, int(json.load(fh).get(src, 0) - time.time()))
    except Exception:
        return 0


def _rest(src, seconds):
    try:
        try:
            with open(_REST_FILE, encoding="utf-8") as fh:
                d = json.load(fh)
        except Exception:
            d = {}
        d[src] = time.time() + seconds
        with open(_REST_FILE, "w", encoding="utf-8") as fh:
            json.dump(d, fh)
    except Exception:
        pass


def _ask(src, url, timeout, headers=None):
    """GET for a paper index: (text, error). HTTP 429 puts the index to rest for as long as it asks."""
    left = resting(src)
    if left:
        return None, "resting %d more min (out of its budget on this network)" % (left // 60 + 1)
    h = {"User-Agent": UA, "Accept": "application/json, text/xml, */*"}
    h.update(headers or {})
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout) as r:
            return r.read().decode("utf-8", "replace"), None
    except urllib.error.HTTPError as e:
        if e.code == 429:
            ra = str(e.headers.get("Retry-After") or "")
            secs = min(max(int(ra), 60), 86400) if ra.isdigit() else 600
            _rest(src, secs)
            return None, "HTTP 429 (out of budget): resting %d min" % (secs // 60)
        return None, "HTTP %d" % e.code
    except Exception as e:
        return None, "%s: %s" % (type(e).__name__, str(e)[:120])


def _keep(records):
    return [r for r in records if r.get("url") and r.get("title")
            and len((r.get("abstract") or "").split()) >= MIN_ABSTRACT_WORDS]


def openalex_works(query=None, n=50, page=1, cites=None, api_url=None, timeout=15.0):
    """papers WITH an abstract. query: a search; cites: an OpenAlex id (W...) -> the papers that cite it;
    api_url: a ready api.openalex.org/works?... address (seeds.tsv). Returns ([record], error or None).
    Without a key the index gives each network address a small daily budget (about 100 searches, measured
    05.12.2026), so one ask brings 50 papers. OPENALEX_API_KEY (the owner's own free key, if he sets one) is
    sent as a header; this code never asks for one."""
    if api_url:
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(api_url).query))
        q["select"] = _OA_SELECT
        flt = q.get("filter", "")
        if "has_abstract" not in flt:
            q["filter"] = (flt + "," if flt else "") + "has_abstract:true"
        q["per-page"] = str(max(int(q.get("per-page", n) or n), n))
    else:
        q = {"per-page": n, "page": page, "select": _OA_SELECT}
        flt = ["has_abstract:true"]
        if cites:
            flt.append("cites:" + cites)
        if query:
            q["search"] = query
        q["filter"] = ",".join(flt)
    key = os.environ.get("OPENALEX_API_KEY", "").strip()
    txt, err = _ask("openalex", "https://api.openalex.org/works?" + urllib.parse.urlencode(q), timeout,
                    {"Authorization": "Bearer " + key} if key else None)
    if err:
        return [], err
    try:
        return _keep(_oa_record(w) for w in json.loads(txt).get("results") or []), None
    except Exception as e:
        return [], "%s: %s" % (type(e).__name__, str(e)[:120])


# ---- PubMed (the US National Library of Medicine): no key, no daily budget; knows the trial type of a paper
_PM = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
_INST_RE = re.compile(r"Universit|Institut|College|Hospital|School|Cent(?:er|re)|Laborator|Academy|Clinic|"
                      r"Inc\b|Ltd\b|LLC|GmbH|Corp|Company|Foundation", re.I)


_PM_DESIGN_RE = re.compile(r"Randomi[sz]ed|Controlled|Meta-Analysis|Systematic Review|Clinical Trial|Protocol|"
                           r"Retract|Preprint|Case Reports|Observational|Review", re.I)


def _short_inst(aff):
    """'Dept of X, University of Y, City. a@b.c' -> 'University of Y' (no e-mail is ever kept)."""
    parts = [p.strip() for p in re.sub(r"\S+@\S+", "", aff or "").split(",") if p.strip()]
    for p in parts:
        if _INST_RE.search(p):
            return p[:80]
    return parts[0][:80] if parts else ""


def _pubmed_records(xml_text):
    out = []
    for art in ET.fromstring(xml_text).iter("PubmedArticle"):
        mc = art.find("MedlineCitation")
        a = mc.find("Article") if mc is not None else None
        if a is None:
            continue
        pmid = (mc.findtext("PMID") or "").strip()
        t = a.find("ArticleTitle")
        title = re.sub(r"\s+", " ", "".join(t.itertext())).strip() if t is not None else ""
        parts = []
        for ab in a.findall("Abstract/AbstractText"):
            txt = re.sub(r"\s+", " ", "".join(ab.itertext())).strip()
            if txt:
                lab = (ab.get("Label") or "").strip().capitalize()
                parts.append((lab + ": " if lab else "") + txt)
        authors, insts = [], []
        for au in a.iter("Author"):
            nm = " ".join(x for x in (au.findtext("ForeName"), au.findtext("LastName")) if x) \
                or (au.findtext("CollectiveName") or "")
            if nm:
                authors.append(nm)
            for af in au.iter("Affiliation"):
                s = _short_inst(af.text)
                if s and s not in insts:
                    insts.append(s)
        types = [p.text for p in a.iter("PublicationType") if p.text]
        types.sort(key=lambda x: 0 if _PM_DESIGN_RE.search(x) else 1)      # the design labels first (three are kept)
        year = a.findtext("Journal/JournalIssue/PubDate/Year") or (a.findtext("Journal/JournalIssue/PubDate/MedlineDate") or "")[:4]
        doi = next((i.text for i in art.iter("ArticleId") if i.get("IdType") == "doi" and i.text), None)
        funders = []
        for g in a.iter("Grant"):
            ag = (g.findtext("Agency") or "").strip()
            if ag and ag not in funders:
                funders.append(ag)
        out.append({"url": ("https://doi.org/" + doi) if doi else "https://pubmed.ncbi.nlm.nih.gov/%s/" % pmid,
                    "title": title.rstrip("."), "year": int(year) if str(year).isdigit() else None,
                    "abstract": " ".join(parts), "authors": authors[:6], "institutions": insts[:3],
                    "funders": funders[:3], "type": "; ".join(types[:3]), "venue": a.findtext("Journal/Title") or "",
                    "cited_by": None, "retracted": any("Retracted" in x for x in types),
                    "preprint": any(x == "Preprint" for x in types), "oa_id": "", "pmid": pmid, "src": "pubmed"})
    return out


def _pubmed_fetch(ids, timeout):
    if not ids:
        return [], None
    txt, err = _ask("pubmed", _PM + "efetch.fcgi?" + urllib.parse.urlencode(
        {"db": "pubmed", "id": ",".join(ids), "retmode": "xml"}), timeout + 10)
    if err:
        return [], err
    try:
        return _keep(_pubmed_records(txt)), None
    except Exception as e:
        return [], "%s: %s" % (type(e).__name__, str(e)[:120])


def pubmed_works(query=None, n=20, page=1, cites=None, timeout=12.0, **_):
    """query: the subject's words (tried as one phrase first, then as separate words);
    cites: a PubMed id -> the papers that cite it."""
    try:
        if cites:
            txt, err = _ask("pubmed", _PM + "elink.fcgi?" + urllib.parse.urlencode(
                {"dbfrom": "pubmed", "linkname": "pubmed_pubmed_citedin", "id": cites, "retmode": "json"}), timeout)
            if err:
                return [], err
            ids = [str(i) for ls in json.loads(txt).get("linksets") or [] for db in ls.get("linksetdbs") or []
                   for i in db.get("links") or []][:n]
            return _pubmed_fetch(ids, timeout)
        words = re.findall(r"[A-Za-z0-9'-]{2,}", query or "")
        if not words:
            return [], None
        terms = (['"%s"' % " ".join(words)] if len(words) > 1 else []) + [" AND ".join(words)]
        for term in terms:
            txt, err = _ask("pubmed", _PM + "esearch.fcgi?" + urllib.parse.urlencode(
                {"db": "pubmed", "term": "(%s) AND hasabstract" % term, "retmode": "json", "retmax": n,
                 "retstart": (page - 1) * n, "sort": "relevance"}), timeout)
            if err:
                return [], err
            ids = json.loads(txt).get("esearchresult", {}).get("idlist") or []
            if ids:
                return _pubmed_fetch(ids, timeout)
        return [], None
    except Exception as e:
        return [], "%s: %s" % (type(e).__name__, str(e)[:120])


# ---- Crossref: every DOI, no key, no budget; its search is loose, so it is the last index asked
def crossref_works(query=None, n=20, page=1, timeout=12.0, bare=False, **_):
    """papers WITH an abstract, matched loosely on all their fields (the loosest of the indexes).
    bare=True: journal articles whatever their record holds -- many small journals give Crossref a title and no
    abstract ('Potential Power of the Pyramidal Structure'); such a record carries "bare": True and an empty
    abstract, and is only an address to open, never a text to grade."""
    if not query:
        return [], None
    params = {"query.bibliographic": query, "rows": n, "offset": (page - 1) * n,
              "filter": "type:journal-article" if bare else "has-abstract:true",
              "select": "DOI,title,abstract,author,issued,type,container-title,funder,is-referenced-by-count"}
    txt, err = _ask("crossref", "https://api.crossref.org/works?" + urllib.parse.urlencode(params), timeout)
    if err:
        return [], err
    try:
        out = []
        for w in json.loads(txt).get("message", {}).get("items") or []:
            aus = w.get("author") or []
            insts = []
            for a in aus:
                for af in a.get("affiliation") or []:
                    s = _short_inst(af.get("name"))
                    if s and s not in insts:
                        insts.append(s)
            dp = (w.get("issued") or {}).get("date-parts") or [[None]]
            out.append({"url": "https://doi.org/" + w["DOI"] if w.get("DOI") else "",
                        "title": re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", (w.get("title") or [""])[0]))).strip(),
                        "year": dp[0][0] if dp and dp[0] else None,
                        "abstract": re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", w.get("abstract") or ""))).strip(),
                        "authors": [" ".join(x for x in (a.get("given"), a.get("family")) if x) for a in aus
                                    if a.get("family")][:6],
                        "institutions": insts[:3],
                        "funders": [f.get("name") for f in (w.get("funder") or []) if f.get("name")][:3],
                        "type": w.get("type") or "", "venue": (w.get("container-title") or [""])[0],
                        "cited_by": w.get("is-referenced-by-count"), "retracted": False,
                        "preprint": w.get("type") == "posted-content", "oa_id": "", "src": "crossref"})
        if bare:
            return [dict(r, bare=True) for r in out if r.get("url") and r.get("title")
                    and len((r.get("abstract") or "").split()) < MIN_ABSTRACT_WORDS], None
        return _keep(out), None
    except Exception as e:
        return [], "%s: %s" % (type(e).__name__, str(e)[:120])


# ---- Europe PMC: PubMed + preprints + agricultural records, WITH abstracts, no key. It also searches the full
# text of open papers, so a field's own phrase ('pyramidal structure') finds experiments that never use the
# popular name ('pyramid power'). Measured 05.12.2026: that phrase brought two enzyme experiments of a group
# no other index had shown. It answered HTTP 503 twice that morning: an error is one skipped ask, no more.
_EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?"


def _plain(s):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(html.unescape(s or "")))).strip()


def _epmc_record(r):
    types = [t for t in ((r.get("pubTypeList") or {}).get("pubType") or []) if isinstance(t, str)]
    types.sort(key=lambda t: 0 if _PM_DESIGN_RE.search(t) else 1)
    aus = (r.get("authorList") or {}).get("author") or []
    insts = []
    for a in aus:
        for af in ((a.get("authorAffiliationDetailsList") or {}).get("authorAffiliation") or []):
            x = _short_inst(af.get("affiliation"))
            if x and x not in insts:
                insts.append(x)
    doi = r.get("doi") or ""
    page = ""
    for u in ((r.get("fullTextUrlList") or {}).get("fullTextUrl") or []):
        if u.get("availabilityCode") in ("OA", "F") and u.get("documentStyle") in ("html", "doi"):
            page = u.get("url") or ""
            break
    return {"url": ("https://doi.org/" + doi) if doi else "https://europepmc.org/article/%s/%s" % (
                r.get("source") or "MED", r.get("id") or ""),
            "title": _plain(r.get("title")).rstrip("."), "year": int(r["pubYear"]) if str(r.get("pubYear") or "").isdigit() else None,
            "abstract": _plain(r.get("abstractText")),
            "authors": [a.get("fullName") for a in aus if a.get("fullName")][:6], "institutions": insts[:3],
            "funders": sorted(set(g.get("agency") for g in ((r.get("grantsList") or {}).get("grant") or [])
                                  if g.get("agency")))[:3],
            "type": "; ".join(types[:3]), "venue": (((r.get("journalInfo") or {}).get("journal") or {}).get("title")) or "",
            "cited_by": r.get("citedByCount"), "retracted": any("retract" in t.lower() for t in types),
            "preprint": r.get("source") == "PPR", "oa_id": "", "src": "epmc",
            "open": r.get("isOpenAccess") == "Y", "page": page}


def epmc_works(query=None, n=20, page=1, timeout=25.0, **_):   # it answers in 2 s or in 24 s (measured 05.12.2026)
    """query: the subject's words (tried as one phrase first, then as separate words) -> papers WITH an abstract."""
    words = re.findall(r"[A-Za-z0-9'-]{2,}", query or "")
    if not words or page > 1:
        return [], None
    terms = (['"%s"' % " ".join(words)] if len(words) > 1 else []) + [" AND ".join(words)]
    try:
        for term in terms:
            txt, err = _ask("epmc", _EPMC + urllib.parse.urlencode(
                {"query": "(%s) AND HAS_ABSTRACT:y" % term, "format": "json", "resultType": "core",
                 "pageSize": n}), timeout)
            if err:
                return [], err
            got = _keep([_epmc_record(r) for r in ((json.loads(txt).get("resultList") or {}).get("result") or [])])
            if got:
                return got, None
        return [], None
    except Exception as e:
        return [], "%s: %s" % (type(e).__name__, str(e)[:120])


# the paper indexes, by name: fn(query=..., n=..., page=..., cites=...) -> ([record], error or None)
PAPER_EYES = {"openalex": openalex_works, "pubmed": pubmed_works, "crossref": crossref_works, "epmc": epmc_works}
PAPER_BATCH = {"openalex": 50, "pubmed": 20, "crossref": 20, "epmc": 20}

# ---- one answer per ask per machine per day: a repeated ask costs no budget and no waiting. The twelve
# pyramid topics ask the same few phrases; within one cloud job they share this folder (it is never committed).
_CACHE_DIR = os.path.join(tempfile.gettempdir(), "miko-paper-cache")
CACHE_HOURS = 24.0


def _cache_path(src, kw):
    key = "%s|%s" % (src, json.dumps(kw, sort_keys=True, default=str))
    return os.path.join(_CACHE_DIR, hashlib.sha1(key.encode("utf-8")).hexdigest()[:24] + ".json")


def cached(src, **kw):
    """the remembered answer to this ask ([record]) or None."""
    try:
        p = _cache_path(src, kw)
        if time.time() - os.path.getmtime(p) > CACHE_HOURS * 3600.0:
            return None
        with open(p, encoding="utf-8") as fh:
            got = json.load(fh)
        return got if isinstance(got, list) else None
    except (OSError, ValueError):
        return None


def ask_papers(src, **kw):
    """one ask to a paper index, through the cache. -> ([record], error or None, from_cache)."""
    got = cached(src, **kw)
    if got is not None:
        return got, None, True
    works, err = PAPER_EYES[src](**kw)
    if err is None:
        try:
            os.makedirs(_CACHE_DIR, exist_ok=True)
            with open(_cache_path(src, kw), "w", encoding="utf-8") as fh:
                json.dump(works, fh)
        except OSError:
            pass
    return works, err, False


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
