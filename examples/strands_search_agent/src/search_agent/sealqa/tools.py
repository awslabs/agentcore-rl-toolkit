"""SealQA's tools: `search` and `visit` on the live web (search_agent.web). Leakage control: huggingface.co is
excluded, and results and pages of the dataset (on any host or mirror, e.g. archive.org or GitHub), of the SealQA
paper or with the dataset's canary string are dropped. Tool output is cut at 40,000 characters."""

from strands import tool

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
MAX_TOOL_CHARS = 40000


def make_tools(state: dict) -> list:
    def guarded(fn, *args) -> str:
        try:
            out = fn(*args)
        except web.InfraError as e:
            state["infra_error"] = str(e)
            return "The tool is unavailable."
        return out[:MAX_TOOL_CHARS] + "\n[output truncated]" if len(out) > MAX_TOOL_CHARS else out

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
        return guarded(web.search_text, query, 10, BLOCKLIST)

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
        return guarded(web.visit, url, goal, BLOCKLIST)

    return [search_tool, visit_tool]
