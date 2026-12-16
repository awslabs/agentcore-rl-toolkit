"""Web tools shared by the benchmarks: the AgentCore Gateway Web Search Tool (SEARCH_GATEWAY_URL, IAM authorization)
and an HTTP fetch with text extraction (HTML, PDF via pypdf, JSON as text).

A throttled search (HTTP 429, or the search service's 429 text in a 200) is retried with backoff. An unavailable
gateway (unset, unreachable, still throttled, 5xx, a malformed reply) raises InfraError, so the app fails the rollout
instead of showing the error to the model.
"""

import io
import json
import os
import random
import re
import time
from urllib.parse import urlparse

import boto3
import httpx
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from bs4 import BeautifulSoup

GATEWAY_URL = os.environ.get("SEARCH_GATEWAY_URL", "")
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"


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


def fetch_text(url: str, blocked=None) -> str:
    """A page's main text (HTML, PDF or JSON), or an error message for the model. blocked(url) -> bool is checked at
    every redirect, before the next request."""

    def check(request):
        if blocked and blocked(str(request.url)):
            raise PermissionError

    try:
        with httpx.Client(follow_redirects=True, timeout=30, event_hooks={"request": [check]}) as client:
            r = client.get(url, headers={"User-Agent": UA})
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
    soup = BeautifulSoup(r.text, "lxml")
    for t in soup(["script", "style", "noscript", "nav", "footer", "header"]):
        t.decompose()
    text = re.sub(r"\n{3,}", "\n\n", soup.get_text("\n")).strip()
    return text or "Error: no extractable text on this page."


def pdf_text(data: bytes) -> str:
    from pypdf import PdfReader

    try:
        text = "\n".join((page.extract_text() or "") for page in PdfReader(io.BytesIO(data)).pages)
    except Exception as e:  # noqa: BLE001 - a malformed PDF is a property of the page, not infra
        return f"Error: could not read the PDF ({type(e).__name__})."
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text or "Error: no extractable text in this PDF."
