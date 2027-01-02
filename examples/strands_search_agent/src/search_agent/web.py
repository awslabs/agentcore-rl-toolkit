"""Web tools shared by the benchmarks: the AgentCore Gateway Web Search Tool (SEARCH_GATEWAY_URL, IAM authorization),
an HTTP fetch with text extraction (HTML, PDF via pypdf, JSON as text), and `visit`, a fetch summarized toward the
agent's goal by a fixed model (gpt-oss-120b on Bedrock, reasoning dropped; the summarizer is part of the environment,
the same for every model).

Wikipedia is fetched live unless WIKIPEDIA_SERVICE_URL names a service that serves it from local dumps
(services/wikipedia/) (GET <service>/fetch?url=<url> -> {"text"}; 404 for a language without a dump, then fetched live).
Wikimedia sites, which answer bursts with 403 or 429, get a descriptive User-Agent and two retries; other sites, four
retries on 429.

A throttled search (HTTP 429, or the search service's 429 text in a 200) is retried with backoff. An unavailable
gateway (unset, unreachable, still throttled, 5xx, a malformed reply) or summarizer raises InfraError, so the app fails
the rollout instead of showing the error to the model.
"""

import io
import json
import os
import random
import re
import time
from dataclasses import dataclass
from urllib.parse import quote, unquote, urlparse

import boto3
import httpx
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.config import Config
from bs4 import BeautifulSoup
from strands import tool

GATEWAY_URL = os.environ.get("SEARCH_GATEWAY_URL", "")
WIKIPEDIA_SERVICE_URL = os.environ.get("WIKIPEDIA_SERVICE_URL", "")
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"
WIKI_UA = "agentcore-rl-toolkit-example/0.1 (research benchmark evaluation; python-httpx)"  # Wikimedia UA policy
WIKIMEDIA = ("wikipedia.org", "wikimedia.org", "wikidata.org", "wiktionary.org", "wikisource.org")
MAX_QUERY_CHARS = 200  # the Web Search Tool rejects longer queries
SUMMARIZER = "openai.gpt-oss-120b-1:0"
SUMMARIZER_MAX_TOKENS = 12288  # reasoning + summary (gpt-oss counts both)
MAX_PAGE_CHARS = 150_000  # page text given to the summarizer (~40K tokens)
SUMMARY_PROMPT = """You are reading a web page on behalf of a research agent. Extract the information on the page that is relevant to the agent's goal.

Goal: {goal}
URL: {url}

Page content:
<<<
{text}
>>>

Instructions:
- Report everything on the page that is relevant to the goal. Quote key facts, names, numbers, and dates exactly as they appear on the page.
- If the relevant information is a list or a table, or the goal asks for one, reproduce every relevant item or row in full. Do not drop, merge, or abbreviate items.
- Use only the page content; do not add outside knowledge or guesses.
- If the page contains nothing relevant to the goal, say so and briefly describe what the page contains.{truncated_note}"""  # noqa: E501


class InfraError(Exception):
    """A search or fetch backend is unavailable: not the model's fault."""


class Throttled(InfraError):
    """The search service's rate limit: HTTP 429, or a 200 whose content is its DependencyFailedException 429 text."""


def gateway(method: str, params: dict) -> dict | int:
    """One SigV4-signed MCP call to the gateway -> its JSON-RPC result, or the HTTP status of a client error."""
    if not GATEWAY_URL:
        raise InfraError("SEARCH_GATEWAY_URL is not set")
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    request = AWSRequest(method="POST", url=GATEWAY_URL, data=body, headers=headers)
    region = urlparse(GATEWAY_URL).hostname.split(".")[-3]
    SigV4Auth(boto3.Session().get_credentials(), "bedrock-agentcore", region).add_auth(request)
    try:
        r = httpx.post(GATEWAY_URL, content=body, headers=dict(request.headers), timeout=60)
    except httpx.HTTPError as e:
        raise InfraError(f"search gateway unreachable ({type(e).__name__})") from None
    if r.status_code >= 500:
        raise InfraError(f"search HTTP {r.status_code}: {r.text[:200]}")
    if r.status_code == 429 or (r.status_code == 200 and "Error code 429" in r.text[:2000]):
        raise Throttled(f"search throttled: {r.text[:200]}")
    if r.status_code in (401, 403):  # the caller may not invoke the gateway: a deployment error, not the model's
        raise InfraError(f"search gateway HTTP {r.status_code}: {r.text[:200]}")
    if r.status_code != 200:
        return r.status_code
    try:
        reply = r.json()
    except ValueError:
        raise InfraError(f"search returned a malformed response: {r.text[:120]!r}") from None
    if "error" in reply:
        raise InfraError(f"search error: {str(reply['error'])[:200]}")
    return reply["result"]


_search_tool = None


def search_tool_name() -> str:
    """The gateway's Web Search Tool, named <target>___WebSearch."""
    global _search_tool
    if _search_tool is None:
        listed = gateway("tools/list", {})
        if isinstance(listed, int):  # another client error, e.g. 404: a wrong gateway URL
            raise InfraError(f"search gateway tools/list HTTP {listed}")
        names = [t["name"] for t in listed["tools"]]
        _search_tool = next(n for n in names if n.endswith("___WebSearch"))
    return _search_tool


def search(query: str, max_results: int, exclude_domains=()) -> list[dict] | int:
    """The search results ({title, url, text}), or the HTTP status of a client error."""
    filters = {"domainFilter": {"exclude": list(exclude_domains)}}
    arguments = {"query": query, "maxResults": max_results, "filters": filters}
    for attempt in range(7):  # throttled: back off (2-64 s, jittered) and retry before treating it as an outage
        try:
            result = gateway("tools/call", {"name": search_tool_name(), "arguments": arguments})
            break
        except Throttled:
            if attempt == 6:
                raise
            time.sleep(2 ** (attempt + 1) * random.uniform(0.5, 1.0))
    if isinstance(result, int):
        return result
    try:
        return json.loads(result["content"][0]["text"]).get("results", [])
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise InfraError(f"search returned a malformed result ({type(e).__name__})") from None


def on(host: str, domains) -> bool:
    return any(host == d or host.endswith("." + d) for d in domains)


@dataclass(frozen=True)
class Blocklist:
    """A benchmark's leakage control: whole domains (also excluded by the search's domain filter), URL markers (e.g.
    its repository or paper, matched anywhere in a percent-decoded, lowercased URL, so on any host or mirror) and text
    markers (e.g. its canary string)."""

    domains: tuple = ()
    urls: tuple = ()
    texts: tuple = ()

    def url(self, url: str) -> bool:
        u = unquote(url or "").lower()
        return on(urlparse(u).hostname or "", self.domains) or any(m in u for m in self.urls)

    def text(self, text: str) -> bool:
        t = (text or "").lower()
        return any(m in t for m in self.texts)


def search_text(query: str, max_results: int, blocklist: Blocklist) -> str:
    """The search results as text for the model, without those the blocklist drops."""
    if len(query) > MAX_QUERY_CHARS:  # the backend's own validation error, returned as an API would
        return f"Error: the search query is too long ({len(query)} characters; at most {MAX_QUERY_CHARS})."
    results = search(query, max_results, blocklist.domains)
    if isinstance(results, int):
        return f"Error: search failed (HTTP {results})."
    results = [
        r
        for r in results
        if not blocklist.url(r.get("url", "")) and not blocklist.text(f"{r.get('title', '')} {r.get('text', '')}")
    ]
    if not results:
        return "No results found."
    return "\n\n".join(
        f"[{i}] {r.get('title', '')}\nURL: {r.get('url', '')}\n{r.get('text', '')}" for i, r in enumerate(results, 1)
    )


def fetch_text(url: str, blocked=None) -> str:
    """A page's main text (HTML, PDF or JSON), or an error message for the model. blocked(url) -> bool is checked at
    every redirect, before the next request."""
    host = (urlparse(url).hostname or "").lower()
    if WIKIPEDIA_SERVICE_URL and on(host, ("wikipedia.org",)):
        try:
            r = httpx.get(f"{WIKIPEDIA_SERVICE_URL}/fetch?url={quote(url, safe='')}", timeout=60)
        except httpx.HTTPError as e:
            raise InfraError(f"Wikipedia service: {type(e).__name__}") from None
        if r.status_code == 200:
            try:
                text = r.json()["text"]
            except (ValueError, KeyError, TypeError):
                text = None
            if not isinstance(text, str):
                raise InfraError("Wikipedia service returned a malformed body")
            return text
        if r.status_code != 404:  # 404: no dump of this language, so the page is fetched live
            raise InfraError(f"Wikipedia service HTTP {r.status_code}")

    def check(request):
        if blocked and blocked(str(request.url)):
            raise PermissionError

    wiki = on(host, WIKIMEDIA)
    attempts = 3 if wiki else 5
    try:
        with httpx.Client(follow_redirects=True, timeout=30, event_hooks={"request": [check]}) as client:
            for attempt in range(
                attempts
            ):  # a rate limit: back off (4-32 s); a site that still refuses goes to the model
                r = client.get(url, headers={"User-Agent": WIKI_UA if wiki else UA})
                if not (r.status_code == 429 or (wiki and r.status_code == 403)):
                    break
                if attempt < attempts - 1:
                    time.sleep(4 * 2**attempt)
    except PermissionError:
        return "Error: this URL is not accessible."
    except httpx.TimeoutException:
        return "Error: request timed out."
    except httpx.HTTPError as e:
        return f"Error: could not fetch the page ({type(e).__name__})."
    if r.status_code >= 400:
        return f"Error: HTTP {r.status_code}."
    ctype = r.headers.get("content-type", "").lower()
    if "pdf" in ctype or r.content[:5] == b"%PDF-":
        return pdf_text(r.content)
    if "json" in ctype:
        try:
            return json.dumps(r.json(), ensure_ascii=False, indent=1)
        except ValueError:
            return r.text
    if "html" not in ctype and "text" not in ctype:
        return f"Error: unsupported content type ({ctype})."
    return html_text(r.text)


def html_text(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for t in soup(["script", "style", "noscript", "nav", "footer", "header"]):
        t.decompose()
    text = re.sub(r"\n{3,}", "\n\n", soup.get_text("\n")).strip()
    return text or "Error: no extractable text on this page."


_bedrock = None


def summarize(url: str, goal: str, text: str) -> str:
    global _bedrock
    if _bedrock is None:
        _bedrock = boto3.client("bedrock-runtime", config=Config(retries={"max_attempts": 8, "mode": "adaptive"}))
    note = "\n- The page was truncated; mention that the summary covers only the first part of the page."
    prompt = SUMMARY_PROMPT.format(
        goal=goal, url=url, text=text[:MAX_PAGE_CHARS], truncated_note=note if len(text) > MAX_PAGE_CHARS else ""
    )
    try:
        r = _bedrock.converse(
            modelId=SUMMARIZER,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"maxTokens": SUMMARIZER_MAX_TOKENS},
        )
    except _bedrock.exceptions.ValidationException as e:  # e.g. a page the model rejects: a property of the page
        return f"Error: the page could not be summarized ({str(e)[:200]})."
    except Exception as e:  # noqa: BLE001
        raise InfraError(f"summarizer: {type(e).__name__}: {str(e)[:200]}") from None
    return "".join(b["text"] for b in r["output"]["message"]["content"] if "text" in b).strip()  # drop reasoning


def visit(url: str, goal: str, blocklist: Blocklist) -> str:
    """The page summarized toward the goal, or an error message for the model."""
    if blocklist.url(url):
        return "Error: this URL is not accessible."
    text = fetch_text(url, blocked=blocklist.url)
    if text.startswith("Error:"):
        return text
    if blocklist.text(text):
        return "Error: this URL is not accessible."
    summary = summarize(url, goal, text)
    return f"URL: {url}\n\n{summary}" if summary else "Error: the page could not be summarized."


def pdf_text(data: bytes) -> str:
    from pypdf import PdfReader

    try:
        text = "\n".join((page.extract_text() or "") for page in PdfReader(io.BytesIO(data)).pages)
    except Exception as e:  # noqa: BLE001 - a malformed PDF is a property of the page, not infra
        return f"Error: could not read the PDF ({type(e).__name__})."
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text or "Error: no extractable text in this PDF."


def guarded(state: dict, fn, *args, max_chars: int = 40000) -> str:
    """A tool's output, cut at max_chars. An InfraError is recorded in state (the episode then fails the rollout)."""
    try:
        out = fn(*args)
    except InfraError as e:
        state["infra_error"] = str(e)
        return "The tool is unavailable."
    return out[:max_chars] + "\n[output truncated]" if len(out) > max_chars else out


def search_and_visit(state: dict, blocklist: Blocklist) -> list:
    """The `search` (10 results) and `visit` tools of the web agents, with the benchmark's blocklist."""

    @tool(
        name="search",
        description="Perform a web search. Returns up to 10 results, each with its URL and a text snippet.",
        inputSchema={
            "type": "object",
            "properties": {"query": {"type": "string", "description": "The search query."}},
            "required": ["query"],
        },
    )
    def search_tool(query: str) -> str:
        return guarded(state, search_text, query, 10, blocklist)

    @tool(
        name="visit",
        description="Open a web page (HTML, PDF, or JSON) and return its content summarized toward the given "
        "information goal.",
        inputSchema={
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "The URL of the page to open."},
                "goal": {
                    "type": "string",
                    "description": "The specific information you want to obtain from this page.",
                },
            },
            "required": ["url", "goal"],
        },
    )
    def visit_tool(url: str, goal: str) -> str:
        return guarded(state, visit, url, goal, blocklist)

    return [search_tool, visit_tool]
