"""HSCodeComp's tools: web_search, web_extract, get_hs_subcategories, get_hs_code_info, validate_hs_code,
search_rulings and read_ruling.

- web_search: the shared Web Search Tool (search_agent.web), 5 results.
- web_extract: the shared fetch with text extraction. CROSS ruling pages are a JavaScript app, so ruling URLs are
  served from the CROSS JSON API, which returns the full ruling text.
- Leakage control (both web tools): huggingface.co and hf.co are excluded (also by the search's domain filter), and so
  is the benchmark's repository (AIDC-AI/Marco-Search-Agent, which holds the test set with its answers) on any host
  or mirror: a URL is checked after percent-decoding, and a fetch is checked again at every redirect.
- get_hs_subcategories, get_hs_code_info, validate_hs_code: the HTS 2025 Revision 15 tree in HTS_DATA_DIR (default
  data/hscodecomp/hts). Ported from AIDC-AI/Marco-Search-Agent@2be90e40,
  Marco-DeepResearch-Family/HSCodeComp/code/custom_hts_tools.py (Apache-2.0); tool logic, outputs and schemas are
  verbatim.
- search_rulings, read_ruling: CBP CROSS rulings in a local corpus (rulings.jsonl of {number, date, tariff, subject,
  text} in HSCODECOMP_RULINGS_DIR, default data/hscodecomp/rulings), ranked by BM25 over each ruling's subject and
  goods description. No network access.

Withholding (a generated training task, `withhold`): search results whose URL, title or text contains a withheld
string (e.g. the task's source ruling number) are dropped, URLs and fetched pages containing one are not shown, and
rulings whose number contains one are left out. Withheld strings are normalized as ruling numbers are (case, spaces
and punctuation, an NY/HQ prefix), so "NY N300700", "n300700" and "N300700" are the same.

Tool output is cut at 20,000 characters. An unavailable search gateway or CROSS API (InfraError) is recorded in
`state`, so the app stops the episode and fails the rollout instead of showing the error to the model.
"""

import json
import logging
import math
import os
import re
import threading
from collections import Counter
from pathlib import Path
from typing import Dict, List
from urllib.parse import unquote, urlparse

import httpx
from strands import tool

from search_agent import web
from search_agent.web import InfraError

EXCLUDE_DOMAINS = ["huggingface.co", "hf.co"]
EXCLUDE_REPO = "aidc-ai/marco-search-agent"  # the benchmark's repository, on any host (github, raw, api, mirrors)
GITHUB_HOSTS = ("github.com", "githubusercontent.com", "githubassets.com")
MAX_RESULTS = 5
MAX_TOOL_CHARS = 20000
CROSS_RULING = re.compile(r"rulings\.cbp\.gov/(?:ruling|api/ruling)/([A-Za-z0-9]+)")


def normalize(record: str) -> str:
    """A ruling number or withheld string as ruling numbers are compared: alphanumerics, lowercase, no NY/HQ prefix."""
    n = re.sub(r"[^a-z0-9]", "", str(record).lower())
    return n[2:] if n.startswith(("ny", "hq")) and len(n) > 7 else n


def withheld(text: str, withhold=()) -> bool:
    t = (text or "").lower()
    return any(w in t for w in withhold)


def blocked(url: str, withhold=()) -> bool:
    u = unquote(url or "").lower()
    host = urlparse(u).hostname or ""
    on = lambda domains: any(host == d or host.endswith("." + d) for d in domains)  # noqa: E731
    return (
        on(EXCLUDE_DOMAINS)
        or EXCLUDE_REPO in u
        or (on(GITHUB_HOSTS) and "/aidc-ai/" in urlparse(u).path + "/")
        or withheld(u, withhold)
    )


def web_search(query: str, withhold=()) -> str:
    results = web.search(query, MAX_RESULTS, EXCLUDE_DOMAINS)
    if isinstance(results, int):
        return f"Error: search failed (HTTP {results})."
    results = [
        r
        for r in results
        if not blocked(r.get("url", ""), withhold)
        and not withheld(f"{r.get('title', '')} {r.get('text', '')}", withhold)
    ]
    if not results:
        return "No results found."
    return "\n\n".join(
        f"[{i}] {r.get('title', '')}\nURL: {r.get('url', '')}\n{r.get('text', '')}" for i, r in enumerate(results, 1)
    )


def web_extract(url: str, withhold=()) -> str:
    if blocked(url, withhold):
        return "Error: this URL is not accessible."
    m = CROSS_RULING.search(url)
    if not m:
        text = web.fetch_text(url, blocked=lambda u: blocked(u, withhold))
        return "Error: this URL is not accessible." if withheld(text, withhold) else text
    try:
        r = httpx.get(
            f"https://rulings.cbp.gov/api/ruling/{m.group(1)}",
            headers={"User-Agent": web.UA},
            timeout=30,
            follow_redirects=True,
        )
    except httpx.TimeoutException:
        return "Error: request timed out."
    except httpx.HTTPError as e:
        return f"Error: could not fetch the page ({type(e).__name__})."
    if r.status_code == 429 or r.status_code >= 500:
        raise InfraError(f"CROSS HTTP {r.status_code}")
    if r.status_code != 200:
        return f"Error: ruling {m.group(1)} not found."
    text = (r.json() or {}).get("text", "")
    return re.sub(r"[\r\f]+", "\n", text).strip() or "Error: empty ruling."


# ---- HTS tree (ported verbatim) ----

logger = logging.getLogger(__name__)

DATA_DIR = Path(os.environ.get("HTS_DATA_DIR", "data/hscodecomp/hts"))
HTS_TREE_PATH = DATA_DIR / "hts_tree.json"
HTS_RAW_PATH = DATA_DIR / "hts_2025_revision_15.json"

_hts_tree: Dict[str, List[Dict]] = {}
_hts_codes: Dict[str, Dict] = {}
_children_index: Dict[str, List[Dict]] = {}
_all_known_codes: Dict[str, str] = {}


def load_hts_tree() -> None:
    """Load HTS tree data and build complete parent→children index."""
    global _hts_tree, _hts_codes, _children_index, _all_known_codes
    if _hts_tree:
        return  # Already loaded

    with open(HTS_TREE_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    _hts_tree = data["tree"]
    _hts_codes = data["codes"]

    # Build COMPLETE children index covering all levels (2→4→6→8→10)
    _children_index.update(_hts_tree)

    # Collect ALL known codes from tree + codes + raw
    all_known_codes: Dict[str, str] = {}

    for key in _hts_tree:
        info = _hts_codes.get(key, {})
        all_known_codes[key] = info.get("desc", "")

    for _parent, children in _hts_tree.items():
        for ch in children:
            code = ch["hs_code"]
            if code not in all_known_codes or not all_known_codes[code]:
                all_known_codes[code] = ch.get("desc", "")

    for code, info in _hts_codes.items():
        if code not in all_known_codes or not all_known_codes[code]:
            all_known_codes[code] = info.get("desc", "")

    # Enrich from raw USITC data
    if HTS_RAW_PATH.exists():
        with open(HTS_RAW_PATH, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        for record in raw_data:
            htsno = (record.get("htsno") or "").replace(".", "").replace(" ", "")
            desc = record.get("description", "")
            if htsno and desc:
                if htsno not in all_known_codes or not all_known_codes[htsno]:
                    all_known_codes[htsno] = desc

    # Register ALL intermediate prefixes
    all_codes_list = list(all_known_codes.keys())
    for code in all_codes_list:
        for prefix_len in [2, 4, 6, 8]:
            if prefix_len < len(code):
                prefix = code[:prefix_len]
                if prefix not in all_known_codes:
                    all_known_codes[prefix] = ""

    # For each level, ensure parent→child mappings exist
    for target_len in [4, 6, 8, 10]:
        parent_len = target_len - 2
        codes_at_level = [c for c in all_known_codes if len(c) == target_len]
        for code in codes_at_level:
            parent = code[:parent_len]
            _children_index.setdefault(parent, [])
            existing = {c["hs_code"] for c in _children_index[parent]}
            if code not in existing:
                desc = all_known_codes.get(code, "")
                is_leaf = code not in _hts_tree and target_len == 10
                if target_len == 4:
                    formatted = code
                elif target_len == 6:
                    formatted = f"{code[:4]}.{code[4:6]}"
                elif target_len == 8:
                    formatted = f"{code[:4]}.{code[4:6]}.{code[6:8]}"
                else:
                    formatted = f"{code[:4]}.{code[4:6]}.{code[6:8]}.{code[8:10]}"
                _children_index[parent].append(
                    {
                        "hs_code": code,
                        "hs_code_formatted": formatted,
                        "desc": desc,
                        "is_leaf": is_leaf,
                    }
                )

    # Post-process: fill empty descriptions
    for _parent, children in list(_children_index.items()):
        for ch in children:
            if not ch.get("desc"):
                code = ch["hs_code"]
                sub_children = _children_index.get(code, [])
                if len(sub_children) == 1:
                    ch["desc"] = sub_children[0].get("desc", "")
                elif sub_children:
                    descs = [c.get("desc", "") for c in sub_children if c.get("desc")]
                    if descs:
                        ch["desc"] = descs[0] + (" (and others)" if len(descs) > 1 else "")

    # Sync back
    for _parent, children in _children_index.items():
        for ch in children:
            code = ch["hs_code"]
            desc = ch.get("desc", "")
            if desc and (code not in all_known_codes or not all_known_codes[code]):
                all_known_codes[code] = desc
    _all_known_codes.update(all_known_codes)

    logger.info(
        "HTS tree loaded: %d tree nodes, %d codes, %d indexed parents",
        len(_hts_tree),
        len(_hts_codes),
        len(_children_index),
    )


# ═══════════════════════════════════════════════════════════════
# Tool Functions
# ═══════════════════════════════════════════════════════════════


def get_hs_subcategories(parent_code: str) -> str:
    """Get child categories for a given parent HS code."""
    load_hts_tree()
    parent_code = re.sub(r"[^0-9]", "", str(parent_code).strip())

    children = _children_index.get(parent_code, [])
    if children:
        lines = []
        for ch in sorted(children, key=lambda x: x["hs_code"]):
            code = ch["hs_code"]
            desc = ch["desc"]
            leaf = " [LEAF]" if ch.get("is_leaf") else ""
            code_info = _hts_codes.get(code, {})
            duty = ""
            if code_info.get("general_duty"):
                duty = f" | Duty: {code_info['general_duty']}"
            lines.append(f"  {code} - {desc}{leaf}{duty}")
        return f"Children of {parent_code} ({len(children)} items):\n" + "\n".join(lines)

    plen = len(parent_code)
    child_len = {2: 4, 4: 6, 6: 8, 8: 10}.get(plen)
    if not child_len:
        return f"No subcategories found for '{parent_code}'. Valid parent code lengths: 2, 4, 6, or 8 digits."

    found = []
    for code, info in _hts_codes.items():
        if code.startswith(parent_code) and len(code) == child_len:
            duty = f" | Duty: {info['general_duty']}" if info.get("general_duty") else ""
            found.append(f"  {code} - {info['desc']}{duty}")

    if found:
        return f"Children of {parent_code} ({len(found)} items):\n" + "\n".join(sorted(found))
    return f"No subcategories found for '{parent_code}'."


def get_hs_code_info(hs_code: str) -> str:
    """Get detailed information for a specific HS code."""
    load_hts_tree()
    hs_code = re.sub(r"[^0-9]", "", str(hs_code).strip())
    info = _hts_codes.get(hs_code)
    if info:
        parts = [
            f"Code: {hs_code} ({info.get('formatted', hs_code)})",
            f"Description: {info['desc']}",
        ]
        if info.get("general_duty"):
            parts.append(f"General Duty: {info['general_duty']}")
        if info.get("special_duty"):
            parts.append(f"Special Duty: {info['special_duty']}")
        chain = []
        for n in [2, 4, 6, 8]:
            if n < len(hs_code):
                prefix = hs_code[:n]
                p_info = _hts_codes.get(prefix)
                if p_info:
                    chain.append(f"  {prefix}: {p_info['desc']}")
        if chain:
            parts.append("Classification path:\n" + "\n".join(chain))
        return "\n".join(parts)

    if hs_code in _all_known_codes:
        desc = _all_known_codes[hs_code]
        parts = [f"Code: {hs_code}"]
        if desc:
            parts.append(f"Description: {desc}")
        sub_children = _children_index.get(hs_code, [])
        if sub_children:
            parts.append(f"Has {len(sub_children)} subcategories — use get_hs_subcategories('{hs_code}') to see them.")
        else:
            parts.append("Type: LEAF (10-digit statistical suffix)")
        return "\n".join(parts)

    return f"Code '{hs_code}' not found in HTS database."


def validate_hs_code(hs_code: str) -> str:
    """Validate whether a 10-digit HS code exists in the HTS database."""
    load_hts_tree()
    hs_code = re.sub(r"[^0-9]", "", str(hs_code).strip())
    if len(hs_code) != 10:
        return f"Invalid: '{hs_code}' is not 10 digits (got {len(hs_code)})."
    if hs_code in _hts_codes:
        info = _hts_codes[hs_code]
        return f"VALID: {hs_code} ({info.get('formatted','')}) - {info['desc']}"
    for n in [8, 6, 4, 2]:
        prefix = hs_code[:n]
        if prefix in _hts_codes:
            return (
                f"INVALID: {hs_code} does not exist. "
                f"Nearest valid prefix: {prefix} ({_hts_codes[prefix]['desc']}). "
                f"Use get_hs_subcategories('{prefix}') to see valid children."
            )
    return f"INVALID: {hs_code} does not exist in HTS database."


# ═══════════════════════════════════════════════════════════════
# Tool Schemas
# ═══════════════════════════════════════════════════════════════

HTS_SUBCATEGORIES_SCHEMA = {
    "name": "get_hs_subcategories",
    "description": (
        "Get child HS code categories for a given parent code. "
        "Use this to drill down the HTS tree: 2-digit->4-digit->6-digit->8-digit->10-digit. "
        "Start with a 2-digit chapter code and progressively narrow down."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "parent_code": {
                "type": "string",
                "description": "Parent HS code (2/4/6/8 digits). E.g., '71' for chapter 71, '7117' for heading 7117.",
            }
        },
        "required": ["parent_code"],
    },
}

HTS_CODE_INFO_SCHEMA = {
    "name": "get_hs_code_info",
    "description": (
        "Get detailed information for a specific HS code including description, " "duty rates, and classification path."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "hs_code": {
                "type": "string",
                "description": "HS code to look up (any length: 2-10 digits).",
            }
        },
        "required": ["hs_code"],
    },
}

HTS_VALIDATE_SCHEMA = {
    "name": "validate_hs_code",
    "description": (
        "Validate whether a 10-digit HS code exists in the US HTS database. "
        "Use this to verify your final answer before submitting."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "hs_code": {
                "type": "string",
                "description": "10-digit HS code to validate.",
            }
        },
        "required": ["hs_code"],
    },
}


# ---- local CBP ruling corpus ----

RULINGS_DIR = Path(os.environ.get("HSCODECOMP_RULINGS_DIR", "data/hscodecomp/rulings"))
STOP = set(
    "a an and or of the for in on to with by from as at not other than its their which whether be is are this "
    "that thereof such similar articles including excluding etc".split()
)
_rulings = None
_rulings_lock = threading.Lock()


def _tokens(text):
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOP or len(w) < 2:
            continue
        if len(w) > 4 and w.endswith("ies"):
            w = w[:-3] + "y"
        elif len(w) > 3 and w.endswith("es") and not w.endswith("ses"):
            w = w[:-2]
        elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


def _goods(text):
    body = re.split(r"\bDear [^:\n]{1,80}:\s*", text, maxsplit=1)[-1]
    return re.sub(r"\s+", " ", body).strip()


def _load_rulings():
    if _rulings is not None:
        return _rulings
    with _rulings_lock:  # one build of the index when many threads search at once
        return _build_rulings()


def _build_rulings():
    global _rulings
    if _rulings is None:
        rows = [json.loads(line) for line in open(RULINGS_DIR / "rulings.jsonl")]
        docs = [Counter(_tokens(f"{r['subject']} {_goods(r['text'])[:1500]}")) for r in rows]
        postings = {}  # term -> [(ruling index, term frequency), ...]
        for i, d in enumerate(docs):
            for t, c in d.items():
                postings.setdefault(t, []).append((i, c))
        lengths = [sum(d.values()) for d in docs]
        _rulings = (rows, {r["number"]: r for r in rows}, postings, lengths, sum(lengths) / len(lengths))
    return _rulings


def _bm25(q, postings, lengths, avg):
    """Ruling indices by BM25 score for the query tokens q, best first (ties: higher index first)."""
    n, k1, b = len(lengths), 1.2, 0.75
    acc = {}
    for t in q:
        if t not in postings:
            continue
        df = len(postings[t])
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        for i, c in postings[t]:
            acc[i] = acc.get(i, 0.0) + idf * c * (k1 + 1) / (c + k1 * (1 - b + b * lengths[i] / avg))
    return [i for _, i in sorted(((s, i) for i, s in acc.items() if s > 0), reverse=True)]


def _fmt(code):
    return f"{code[:4]}.{code[4:6]}.{code[6:]}" if len(code) >= 8 else code


def search_rulings(query: str, max_results: int = 6, withhold=()) -> str:
    """Up to max_results CBP rulings on goods like the query, with their tariff numbers and goods descriptions."""
    rows, _, postings, lengths, avg = _load_rulings()
    q = _tokens(str(query))
    if not q:
        return "Error: the query has no searchable words."
    ranked = _bm25(q, postings, lengths, avg)
    hits = [rows[i] for i in ranked if not withheld(normalize(rows[i]["number"]), withhold)]
    k = max(1, min(int(max_results or 6), 10))
    if not hits:
        return f"No rulings match '{query}'."
    out = [f"CBP rulings on goods like '{query}' (read one in full with read_ruling):"]
    for r in hits[:k]:
        rev = f"; REVOKED by {r['revoked_by']}" if r.get("revoked_by") else ""
        out.append(
            f"\n{r['number']} ({r['date']}) - tariff {', '.join(_fmt(c) for c in r['tariff'])}{rev}\n"
            f"  Subject: {r['subject'][:200]}\n  Goods: {_goods(r['text'])[:500]}"
        )
    return "\n".join(out)


def read_ruling(number: str, withhold=()) -> str:
    """The full text of one ruling of the local corpus."""
    _, by, *_ = _load_rulings()
    n = normalize(number)
    r = by.get(n.upper())
    if r is None or withheld(n, withhold):
        return f"Error: ruling {number} is not in the ruling corpus."
    return re.sub(r"^\[evidence #\d+\]\s*", "", r["text"])


SEARCH_RULINGS_SCHEMA = {
    "name": "search_rulings",
    "description": (
        "Search U.S. CBP customs rulings (CROSS) for goods similar to a product and get each ruling's "
        "number, date, tariff classification and a description of the goods. Use it to find how CBP has "
        "classified similar goods."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "A description of the goods, e.g. 'zinc alloy keychain with charm'.",
            },
            "max_results": {"type": "integer", "description": "Rulings to return (default 6, at most 10)."},
        },
        "required": ["query"],
    },
}
READ_RULING_SCHEMA = {
    "name": "read_ruling",
    "description": "Read the full text of a CBP ruling found with search_rulings, by its number (e.g. N300700).",
    "parameters": {
        "type": "object",
        "properties": {"number": {"type": "string", "description": "The ruling number."}},
        "required": ["number"],
    },
}


def make_tools(state: dict, withhold=()) -> list:
    """The seven tools of one episode, withholding `withhold`."""
    withhold = tuple(n for n in (normalize(w) for w in withhold if w) if n)

    def guarded(fn, *args) -> str:
        try:
            out = fn(*args)
        except InfraError as e:
            state["infra_error"] = str(e)
            return "The tool is unavailable."
        return out[:MAX_TOOL_CHARS] + "\n[output truncated]" if len(out) > MAX_TOOL_CHARS else out

    @tool(
        name="web_search",
        description="Search the web. Returns the top results with title, URL, and an excerpt of the page text.",
        inputSchema={
            "type": "object",
            "properties": {"query": {"type": "string", "description": "The search query."}},
            "required": ["query"],
        },
    )
    def web_search_tool(query: str) -> str:
        return guarded(web_search, query, withhold)

    @tool(
        name="web_extract",
        description="Fetch a web page by URL and return its main text content.",
        inputSchema={
            "type": "object",
            "properties": {"url": {"type": "string", "description": "The URL to fetch."}},
            "required": ["url"],
        },
    )
    def web_extract_tool(url: str) -> str:
        return guarded(web_extract, url, withhold)

    def spec(schema: dict) -> dict:
        return {"name": schema["name"], "description": schema["description"], "inputSchema": schema["parameters"]}

    @tool(**spec(HTS_SUBCATEGORIES_SCHEMA))
    def get_hs_subcategories_tool(parent_code: str) -> str:
        return guarded(get_hs_subcategories, parent_code)

    @tool(**spec(HTS_CODE_INFO_SCHEMA))
    def get_hs_code_info_tool(hs_code: str) -> str:
        return guarded(get_hs_code_info, hs_code)

    @tool(**spec(HTS_VALIDATE_SCHEMA))
    def validate_hs_code_tool(hs_code: str) -> str:
        return guarded(validate_hs_code, hs_code)

    @tool(**spec(SEARCH_RULINGS_SCHEMA))
    def search_rulings_tool(query: str, max_results: int = 6) -> str:
        return guarded(search_rulings, query, max_results, withhold)

    @tool(**spec(READ_RULING_SCHEMA))
    def read_ruling_tool(number: str) -> str:
        return guarded(read_ruling, number, withhold)

    return [
        web_search_tool,
        web_extract_tool,
        get_hs_subcategories_tool,
        get_hs_code_info_tool,
        validate_hs_code_tool,
        search_rulings_tool,
        read_ruling_tool,
    ]
