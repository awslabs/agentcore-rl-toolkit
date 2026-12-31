"""The LiveBrowseComp verdict parsing (no network: the judge is stubbed with fixed replies)."""

import pytest
from search_agent.livebrowsecomp import reward


class Judge:
    def __init__(self, replies):
        self.replies = list(replies)

    def converse(self, **kwargs):
        return {"output": {"message": {"content": [{"text": self.replies.pop(0)}]}}}


def verdict(monkeypatch, *replies):
    judge = Judge(replies)
    monkeypatch.setattr(reward, "_bedrock", judge)
    return reward.judge("q", "an answer", "gold")[0], len(judge.replies)


@pytest.mark.parametrize(
    "reply", ["correct: yes", "Correct: Yes", "**correct:** yes", "**correct**: Yes\nconfidence: 90"]
)
def test_the_verdict_in_any_format(monkeypatch, reply):
    assert verdict(monkeypatch, "extracted_final_answer: x\n" + reply) == (True, 0)
    assert verdict(monkeypatch, reply.lower().replace("yes", "no")) == (False, 0)


def test_the_last_verdict_counts(monkeypatch):
    assert verdict(monkeypatch, "reasoning: whether it is correct: no difference matters.\ncorrect: yes")[0]


def test_a_reply_without_a_verdict_is_asked_again(monkeypatch):
    assert verdict(monkeypatch, "reasoning: they match", "[correct_answer]: gold\ncorrect: yes") == (True, 0)
    with pytest.raises(RuntimeError, match="no verdict"):
        verdict(monkeypatch, *["incorrect"] * reward.MAX_ASKS)


def test_no_answer_is_incorrect_without_a_judge(monkeypatch):
    monkeypatch.setattr(reward, "_bedrock", Judge([]))
    assert reward.judge("q", "  ", "gold") == (False, "")
