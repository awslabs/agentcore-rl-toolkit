"""The shared episode: its stops, and the forced answer (no network: the model follows a script)."""

import pytest
from botocore.exceptions import ClientError
from search_agent import episode
from strands import tool
from strands.models import Model
from strands.types.exceptions import ContextWindowOverflowException

CALL = {"name": "look", "input": "{}"}
THOUGHT = {"thinking": "Let me see."}


class Script(Model):
    """Replies in turn: a text, a tool call (CALL), a thought (THOUGHT) or a list of those, optionally as (reply, stop
    reason), or an exception. used: the input tokens it reports for each call."""

    def __init__(self, replies, used=()):
        self.replies, self.used = list(replies), list(used)
        self.prompts, self.max_tokens = [], []
        self.config = {"max_tokens": 8192}

    def update_config(self, **config):
        self.config.update(config)

    def get_config(self):
        return self.config

    def structured_output(self, *args, **kwargs):
        raise NotImplementedError

    async def stream(self, messages, *args, **kwargs):
        self.prompts.append([(m["role"], [next(iter(b)) for b in m["content"]]) for m in messages])
        self.max_tokens.append(self.config["max_tokens"])
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        text, stop = reply if isinstance(reply, tuple) else (reply, None)
        yield {"messageStart": {"role": "assistant"}}
        for part in text if isinstance(text, list) else [text]:
            if part is CALL:
                start = {"toolUse": {"name": "look", "toolUseId": f"t{len(self.prompts)}"}}
                yield {"contentBlockStart": {"start": start}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": CALL["input"]}}}}
                stop = stop or "tool_use"
            elif part is THOUGHT:
                yield {"contentBlockStart": {"start": {}}}
                yield {"contentBlockDelta": {"delta": {"reasoningContent": {"text": part["thinking"]}}}}
            else:
                yield {"contentBlockStart": {"start": {}}}
                yield {"contentBlockDelta": {"delta": {"text": part}}}
            yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": stop or "end_turn"}}
        n = self.used.pop(0) if self.used else 10
        yield {
            "metadata": {
                "usage": {"inputTokens": n, "outputTokens": 1, "totalTokens": n + 1},
                "metrics": {"latencyMs": 1},
            }
        }


@pytest.fixture
def play(monkeypatch):
    def run(replies, used=(), broken=False, **kwargs):
        model, state = Script(replies, used), {}
        monkeypatch.setattr(episode, "make_model", lambda config, max_tokens: model)

        @tool
        def look() -> str:
            """Look."""
            if broken:
                state["infra_error"] = "the gateway is down"
            return "seen"

        return *episode.run_episode({}, "question", [look], state, **kwargs), state, model

    return run


BLOCKED = ClientError({"Error": {"Code": "x", "Message": "blocked by content filtering policy"}}, "ConverseStream")


def test_stops_without_a_forced_answer(play):
    assert play([CALL, "42"])[:3] == ("completed", "42", 2)
    assert play([CALL, CALL], max_turns=2)[:3] == ("max_turns", "", 2)
    assert play([CALL, "never sent"], used=[130_000])[:2] == ("context_exceeded", "")
    assert play([("half an ans", "max_tokens")])[:3] == ("completed", "half an ans", 1)
    assert play([("no", "content_filtered")])[:2] == ("refusal", "")
    assert play([BLOCKED])[:2] == ("refusal", "")


def test_a_reply_cut_off_before_its_answer(play):
    assert play([([CALL], "max_tokens")])[:3] == ("max_tokens", "", 0)
    assert play([([THOUGHT], "max_tokens")])[:3] == ("max_tokens", "", 0)
    assert play([(["so far", CALL], "max_tokens")])[:3] == ("max_tokens", "so far", 1)
    assert play([([THOUGHT, "half an ans"], "max_tokens")])[:2] == ("completed", "half an ans")


@pytest.mark.parametrize("cut", [[CALL], [THOUGHT], ["Next I will visit Y.", CALL], [THOUGHT, "Next, Y.", CALL]])
def test_a_forced_answer_after_a_cut_off_reply(play, cut):
    stop, text, _, state, model = play([CALL, (cut, "max_tokens"), "forced"], force_prompt="answer now")
    assert (stop, text, state["forced"]) == ("max_tokens", "forced", True)
    roles = [role for role, _ in model.prompts[-1]]
    assert all(a != b for a, b in zip(roles, roles[1:], strict=False))  # the roles still alternate
    assert all(blocks != ["reasoningContent"] for _, blocks in model.prompts[-1])


def test_an_infrastructure_error_fails_the_episode(play):
    with pytest.raises(RuntimeError, match="gateway is down"):
        play([CALL, "never sent"], broken=True)
    with pytest.raises(RuntimeError, match="gateway is down"):
        play([CALL, "never sent"], broken=True, max_turns=1, force_prompt="answer now")


def test_a_forced_answer_after_the_last_turn(play):
    stop, text, turns, state, model = play([CALL, "forced"], max_turns=1, force_prompt="answer now")
    assert (stop, text, turns, state["forced"]) == ("max_turns", "forced", 2, True)
    assert model.prompts[-1][-1] == ("user", ["toolResult", "text"])  # the prompt joins the tool result
    assert model.max_tokens == [8192, 8192 - episode.FORCE_MARGIN]


def test_a_forced_answer_after_the_context_is_full(play):
    stop, text, _, _, model = play([CALL, CALL, "forced"], used=[10, 130_000], force_prompt="answer now")
    assert (stop, text) == ("context_exceeded", "forced")
    assert len(model.prompts[-1]) == len(model.prompts[-2])  # back at the last history that fit


def test_a_forced_answer_after_the_server_refuses_the_context(play):
    """The server's context can be shorter than max_context: only a call that succeeded is known to fit."""
    too_long = ContextWindowOverflowException("too long")
    stop, text, _, _, model = play([CALL, CALL, too_long, "forced"], force_prompt="answer now")
    assert (stop, text) == ("context_exceeded", "forced")
    assert [len(p) for p in model.prompts] == [1, 3, 5, 3]
    # also when it refuses the forced turn itself
    stop, text, _, _, model = play([CALL, CALL, too_long, "forced"], max_turns=2, force_prompt="answer now")
    assert (stop, text) == ("max_turns", "forced")
    assert [len(p) for p in model.prompts] == [1, 3, 5, 3]


def test_no_answer_if_the_forced_turn_does_not_fit(play):
    stop, text, _, state, model = play(["never sent"], max_context=100, force_prompt="answer now")
    assert (stop, text, state["forced"], model.prompts) == ("context_exceeded", "", True, [])


def test_a_forced_turn_that_only_calls_a_tool_has_no_answer(play):
    assert play([["thinking", CALL], CALL], max_turns=1, force_prompt="answer now")[1] == ""


def test_only_the_listed_stops_are_forced(play):
    stop, text, _, state, _ = play([CALL], used=[130_000], force_prompt="answer now", force_on=("max_turns",))
    assert (stop, text, state["forced"]) == ("context_exceeded", "", False)
    assert not play(["42"], force_prompt="answer now")[3]["forced"]
