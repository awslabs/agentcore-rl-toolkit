"""Leakage control and withholding of the HSCodeComp tools (no network: redirects are served by a mock transport)."""

import httpx
import pytest
from search_agent import web
from search_agent.hscodecomp import tools

REPO_RAW = "https://raw.githubusercontent.com/AIDC-AI/Marco-Search-Agent/main/HSCodeComp/data/test_data.jsonl"


@pytest.mark.parametrize(
    "url",
    [
        REPO_RAW,
        "https://github.com/AIDC-AI/Marco-Search-Agent",
        "https://github.com:443/AIDC-AI/Marco-Search-Agent",
        "https://www.github.com/aidc-ai/Marco-Search-Agent",
        "https://api.github.com/repos/AIDC-AI/Marco-Search-Agent/contents/x",
        "https://github.com/AIDC-AI%2FMarco-Search-Agent",
        "https://cdn.jsdelivr.net/gh/AIDC-AI/Marco-Search-Agent@main/x",
        "https://huggingface.co/datasets/x",
        "https://hf.co/datasets/x",
    ],
)
def test_benchmark_sources_are_blocked(url):
    assert tools.blocked(url)


@pytest.mark.parametrize(
    "url", ["https://hts.usitc.gov/search?query=9113", "https://github.com/someone/else", "https://www.besthf.com/x"]
)
def test_other_pages_are_allowed(url):
    assert not tools.blocked(url)


def test_redirects_are_checked(monkeypatch):
    def handler(request):
        if request.url.host == "short.example":
            return httpx.Response(302, headers={"Location": REPO_RAW})
        raise AssertionError(f"followed a redirect to {request.url}")

    real_client = httpx.Client
    monkeypatch.setattr(web.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    assert tools.web_extract("https://short.example/abc") == "Error: this URL is not accessible."


@pytest.mark.parametrize("record", ["NY N300700", "N300700", "n300700", " ny-n300700 "])
def test_withheld_records_are_normalized(record):
    withhold = (tools.normalize(record),)
    assert tools.withheld(tools.normalize("N300700"), withhold)
    assert tools.withheld("see ruling NY N300700 of 2019", withhold)
    assert tools.blocked("https://rulings.cbp.gov/ruling/N300700", withhold)
    assert not tools.withheld(tools.normalize("N300701"), withhold)
