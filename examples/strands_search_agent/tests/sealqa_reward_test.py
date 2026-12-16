"""The SealQA grade parsing (no network: the judge is stubbed with fixed replies)."""

import pytest
from search_agent.sealqa import reward


class Judge:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def converse(self, messages, **kwargs):
        self.calls.append(messages)
        return {"output": {"message": {"content": [{"text": self.replies.pop(0)}]}}}


@pytest.fixture
def judge(monkeypatch):
    def use(*replies):
        j = Judge(replies)
        monkeypatch.setattr(reward, "_bedrock", j)
        return j

    return use


def test_a_letter_is_the_grade(judge):
    judge(" B\n")
    assert reward.grade("q", "gold", "answer")[::2] == ("B", 0)


def test_a_word_is_asked_again_not_parsed(judge):
    j = judge("NOT_ATTEMPTED", "C")  # the first capital letter of NOT_ATTEMPTED would have been read as A
    assert reward.grade("q", "gold", "answer")[::2] == ("C", 1)
    assert j.calls[1][-1]["content"][0]["text"] == reward.REASK


def test_a_judge_without_a_letter_fails(judge):
    judge("CORRECT", "CORRECT", "CORRECT")
    with pytest.raises(RuntimeError):
        reward.grade("q", "gold", "answer")


def test_no_answer_is_c_without_a_judge(judge):
    j = judge()
    assert reward.grade("q", "gold", "  ") == ("C", "", 0)
    assert not j.calls
