"""The shared blocklist and visit (no network: pages come from a mock transport, the summarizer is stubbed)."""

import httpx
import pytest
from search_agent import web
from search_agent.sealqa.tools import BLOCKLIST


@pytest.mark.parametrize(
    "url",
    [
        "https://arxiv.org/abs/2506.01062",
        "https://www.arxiv.org/pdf/2506.01062v2",
        "https://arxiv.org/abs%2F2506.01062",
        "https://www.alphaxiv.org/abs/2506.01062",
        "https://huggingface.co/datasets/vtllms/sealqa",
        "https://hf.co/datasets/vtllms/sealqa",
        "https://web.archive.org/web/2025/https://huggingface.co/datasets/vtllms/sealqa",
        "https://r.jina.ai/https://huggingface.co/datasets/vtllms/sealqa/viewer",
        "https://github.com/vtllms/sealqa",
    ],
)
def test_benchmark_sources_are_blocked(url):
    assert BLOCKLIST.url(url)


def test_other_pages_and_canaries():
    assert not BLOCKLIST.url("https://en.wikipedia.org/wiki/Seal")
    assert BLOCKLIST.text("... SEALQA:4b96438a ...")


@pytest.fixture
def pages(monkeypatch):
    """Serve pages from a dict ({url: (status, headers, body)}) and summarize by returning the page text."""
    served = {}

    def handler(request):
        status, headers, body = served[str(request.url)]
        return httpx.Response(status, headers=headers, text=body)

    real_client = httpx.Client
    monkeypatch.setattr(web.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(web, "summarize", lambda url, goal, text: text)
    return served


def test_visit_checks_redirects(pages):
    pages["https://short.example/a"] = (302, {"Location": "https://arxiv.org/abs/2506.01062"}, "")
    assert web.visit("https://short.example/a", "goal", BLOCKLIST) == "Error: this URL is not accessible."


def test_visit_drops_pages_with_the_canary(pages):
    pages["https://mirror.example/x"] = (200, {"content-type": "text/html"}, "<p>sealqa:4b96438a</p>")
    assert web.visit("https://mirror.example/x", "goal", BLOCKLIST) == "Error: this URL is not accessible."


def test_visit_summarizes_other_pages(pages):
    pages["https://ok.example/x"] = (200, {"content-type": "text/html"}, "<p>The answer is 42.</p>")
    assert web.visit("https://ok.example/x", "goal", BLOCKLIST) == "URL: https://ok.example/x\n\nThe answer is 42."


@pytest.mark.parametrize("body", ["<html>busy</html>", '{"title": "Seal"}', '{"text": null}'])
def test_wikipedia_service_malformed_body_is_an_infra_error(monkeypatch, body):
    monkeypatch.setattr(web, "WIKIPEDIA_SERVICE_URL", "http://wiki.local")
    monkeypatch.setattr(web.httpx, "get", lambda url, timeout: httpx.Response(200, text=body))
    with pytest.raises(web.InfraError):
        web.fetch_text("https://en.wikipedia.org/wiki/Seal")
