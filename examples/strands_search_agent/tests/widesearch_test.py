"""WideSearch's blocklist, tools and scoring (no network: the judge is stubbed with fixed replies)."""

import pytest
from search_agent import web
from search_agent.widesearch.tools import BLOCKLIST, make_tools

pytest.importorskip("dateparser", reason="needs the widesearch extra")
from search_agent.widesearch.official_eval import llm  # noqa: E402
from search_agent.widesearch.reward import evaluate  # noqa: E402


@pytest.mark.parametrize(
    "url",
    [
        "https://huggingface.co/datasets/ByteDance-Seed/WideSearch",
        "https://hf.co/datasets/ByteDance-Seed/WideSearch",
        "https://github.com/ByteDance-Seed/WideSearch",
        "https://raw.githubusercontent.com/ByteDance-Seed/WideSearch/main/README.md",
        "https://web.archive.org/web/2025/https://huggingface.co/datasets/ByteDance-Seed/WideSearch",
        "https://r.jina.ai/https://widesearch-seed.github.io/",
        "https://arxiv.org/pdf/2508.07999v2",
    ],
)
def test_benchmark_sources_are_blocked(url):
    assert BLOCKLIST.url(url)


def test_the_tools_keep_the_official_schemas_and_bound_the_results(monkeypatch):
    asked = []
    monkeypatch.setattr(web, "search_text", lambda query, n, blocklist: asked.append(n) or "x" * 50_000)
    search, view = make_tools({})
    assert (search.tool_name, view.tool_name) == ("search_global", "text_browser_view")
    assert search(query="q", count=100).endswith("[output truncated]") and search(query="q", count=0)
    assert asked == [25, 1]


EVALUATION = {
    "required": ["name", "city"],
    "unique_columns": ["name"],
    "eval_pipeline": {
        "name": {"preprocess": ["norm_str"], "metric": ["exact_match"]},
        "city": {"preprocess": ["norm_str"], "metric": ["llm_judge"], "criterion": "the same city"},
    },
}
TABLE = "| Name | City |\n|---|---|\n| A | Paris, France |\n| B | Rome |\n"
KEYS, SCORES = '```json\n{"A": "A", "B": "B"}\n```', '```json\n{"idx_0": 1, "idx_1": 0}\n```'


class Judge:
    def __init__(self, replies):
        self.replies, self.asked = list(replies), []

    def converse(self, messages, **kwargs):
        self.asked.append(messages[-1]["content"][0]["text"])
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return {"output": {"message": {"content": [{"text": reply}]}}}


def score(monkeypatch, response, *replies):
    judge = Judge(replies)
    monkeypatch.setattr(llm, "_bedrock", judge)
    return evaluate("t", "q", EVALUATION, "Name,City\nA,Paris\nB,Milan\n", response), judge


def test_item_f1(monkeypatch):
    result, _ = score(monkeypatch, TABLE, KEYS, SCORES)
    assert (result.f1_by_item, result.f1_by_row, result.score) == (0.75, 0.5, 0.0)


def test_a_judge_reply_without_json_is_asked_again(monkeypatch):
    result, judge = score(monkeypatch, TABLE, KEYS, "Both look right.", SCORES)
    assert result.f1_by_item == 0.75 and judge.asked[-1] == llm.REASK


def test_a_failing_judge_fails_the_episode(monkeypatch):
    with pytest.raises(RuntimeError, match="the judge failed: ThrottlingException"):
        score(monkeypatch, TABLE, KEYS, RuntimeError("ThrottlingException"))
    with pytest.raises(RuntimeError, match="the judge failed: no JSON"):
        score(monkeypatch, TABLE, *["Both look right."] * llm.MAX_ASKS)


@pytest.mark.parametrize("response", ["", "I could not find it.", "| Name |\n|---|\n| A | B | C | D |\n| |"])
def test_a_response_without_a_readable_table_scores_0(monkeypatch, response):
    assert score(monkeypatch, response, KEYS, SCORES, SCORES)[0].f1_by_item == 0


def test_empty_cells_in_a_date_column(monkeypatch):  # pandas 3 would score the whole table 0
    evaluation = {
        "required": ["name", "opened"],
        "unique_columns": ["name"],
        "eval_pipeline": {
            "name": {"preprocess": ["norm_str"], "metric": ["exact_match"]},
            "opened": {"preprocess": ["norm_date"], "metric": ["exact_match"]},
        },
    }
    monkeypatch.setattr(llm, "_bedrock", Judge([KEYS]))
    table = "| Name | Opened |\n|---|---|\n| A | May 1, 2020 |\n| B | |\n"
    assert evaluate("t", "q", evaluation, "Name,Opened\nA,2020-05-01\nB,\n", table).f1_by_item == 1.0
