"""WideSearch's tools, `search_global` and `text_browser_view`, on the live web (search_agent.web), with the official
names, descriptions and parameters (prompts/tools_en.json, from src/agent/prompt.py). Leakage control: huggingface.co
and the benchmark's site are excluded, and results and pages of the benchmark (by name, on any host or mirror) or of its
paper are dropped."""

import json
from pathlib import Path

from strands import tool

from search_agent import web

TOOLS = json.loads((Path(__file__).parent / "prompts/tools_en.json").read_text())
BLOCKLIST = web.Blocklist(
    domains=("huggingface.co", "hf.co", "widesearch-seed.github.io"),
    urls=(
        "bytedance-seed/widesearch",  # the dataset and the repository by name, on any host or mirror
        "widesearch-seed.github.io",
        "arxiv.org/abs/2508.07999",
        "arxiv.org/html/2508.07999",
        "arxiv.org/pdf/2508.07999",
        "alphaxiv.org/abs/2508.07999",
    ),
)
MAX_RESULTS = 25  # the Web Search Tool's limit


def spec(name: str) -> dict:
    return {"name": name, "description": TOOLS[name]["description"], "inputSchema": TOOLS[name]["parameters"]}


def make_tools(state: dict) -> list:
    @tool(**spec("search_global"))
    def search_global(query: str, count: int = 10, summary_type: str = "short", use_english: bool = False) -> str:
        # summary_type and use_english have no counterpart in the search backend
        return web.guarded(state, web.search_text, query, min(max(count, 1), MAX_RESULTS), BLOCKLIST)

    @tool(**spec("text_browser_view"))
    def text_browser_view(url: str, description: str) -> str:
        return web.guarded(state, web.visit, url, description, BLOCKLIST)

    return [search_global, text_browser_view]
