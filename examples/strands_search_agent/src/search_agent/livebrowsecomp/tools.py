"""LiveBrowseComp's tools: `search` and `visit` on the live web (search_agent.web), as in the paper (Appendix C).
Leakage control: huggingface.co and the benchmark's site are excluded, and results and pages of the benchmark (by name,
on any host or mirror), of its paper or with its canary string are dropped."""

from search_agent import web

BLOCKLIST = web.Blocklist(
    domains=("huggingface.co", "hf.co", "livebrowsecomp.github.io"),
    urls=(
        "livebrowsecomp",  # the dataset, the repository and the site by name, on any host or mirror
        "arxiv.org/abs/2605.28721",
        "arxiv.org/html/2605.28721",
        "arxiv.org/pdf/2605.28721",
        "alphaxiv.org/abs/2605.28721",
    ),
    texts=("livebrowsecomp:7a3f9c21",),  # the dataset's canary string
)


def make_tools(state: dict) -> list:
    return web.search_and_visit(state, BLOCKLIST)
