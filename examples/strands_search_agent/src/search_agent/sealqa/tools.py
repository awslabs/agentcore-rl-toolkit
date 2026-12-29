"""SealQA's tools: `search` and `visit` on the live web (search_agent.web). Leakage control: huggingface.co is
excluded, and results and pages of the dataset (on any host or mirror, e.g. archive.org or GitHub), of the SealQA
paper or with the dataset's canary string are dropped. Tool output is cut at 40,000 characters."""

from search_agent import web

BLOCKLIST = web.Blocklist(
    domains=("huggingface.co", "hf.co"),
    urls=(
        "vtllms/sealqa",  # the dataset by name, on any host or mirror
        "arxiv.org/abs/2506.01062",
        "arxiv.org/html/2506.01062",
        "arxiv.org/pdf/2506.01062",
        "alphaxiv.org/abs/2506.01062",
    ),
    texts=("sealqa:4b96438a",),  # the dataset's canary string
)


def make_tools(state: dict) -> list:
    return web.search_and_visit(state, BLOCKLIST)
