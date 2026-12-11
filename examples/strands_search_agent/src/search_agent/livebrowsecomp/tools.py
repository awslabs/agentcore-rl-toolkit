"""LiveBrowseComp's tools: `search` and `visit` on the live web (search_agent.web), as in the paper (Appendix C).
Leakage control: huggingface.co and the benchmark's site are excluded, and results and pages of its repository and
paper, or with its canary string, are dropped."""

from search_agent import web

BLOCKLIST = web.Blocklist(
    domains=("huggingface.co", "hf.co", "livebrowsecomp.github.io"),
    urls=(
        "github.com/livebrowsecomp",
        "forival/livebrowsecomp",
        "arxiv.org/abs/2605.28721",
        "arxiv.org/html/2605.28721",
        "arxiv.org/pdf/2605.28721",
        "alphaxiv.org/abs/2605.28721",
    ),
    texts=("livebrowsecomp:7a3f9c21",),  # the dataset's canary string
)


def make_tools(state: dict) -> list:
    return web.search_and_visit(state, BLOCKLIST)
