"""The episode shared by the agents: one Strands agent run under a turn limit and a context budget.

The budget is the same for every model (prompt + maximum output, the vLLM rule), whatever its own window. A tool's
infrastructure error (recorded in `state["infra_error"]`) ends the episode and fails the rollout instead of the model
continuing without the tool. An episode that runs out of turns or context has no answer, unless the benchmark's
protocol forces one: `force_prompt` then gets one more turn.
"""

import re

from botocore.exceptions import ClientError
from strands import Agent
from strands.hooks import AfterModelCallEvent, BeforeModelCallEvent, HookProvider
from strands.models.openai import OpenAIModel
from strands.types.exceptions import ContextWindowOverflowException, EventLoopException, MaxTokensReachedException

from search_agent.model import make_model

MAX_TOKENS = 8192
MAX_CONTEXT = 131072
FORCE_MARGIN = 512  # output tokens a forced reply gives up, so that its longer prompt still fits
# what Strands writes in place of a tool call cut off at the output limit
TRUNCATED_TOOL_USE = re.compile(
    r"The selected tool .+'s tool use was incomplete due to maximum token limits being reached\."
)


class _Guard(HookProvider):
    """Cancels the next model call after an infrastructure error, or when its prompt plus max_tokens exceeds
    max_context. fit_len is the history length of the last call that succeeded: the server's context may be shorter."""

    def __init__(self, state: dict, max_tokens: int, max_context: int):
        self.state, self.max_tokens, self.max_context = state, max_tokens, max_context
        self.fit_len = self.sent_len = 0

    def register_hooks(self, registry, **_):
        registry.add_callback(BeforeModelCallEvent, self._before)
        registry.add_callback(AfterModelCallEvent, self._after)

    def _before(self, event):
        self.sent_len = 0  # a cancelled call is not sent
        if "infra_error" in self.state:
            event.cancel = True
        elif (event.projected_input_tokens or 0) + self.max_tokens > self.max_context:
            self.state["context_exceeded"] = True
            event.cancel = True
        else:
            self.sent_len = len(event.agent.messages)

    def _after(self, event):
        if self.sent_len and event.exception is None:
            self.fit_len = self.sent_len


def _call(agent: Agent, state: dict, prompt: str | None, turns: int) -> str:
    """agent(prompt) for up to `turns` turns -> completed | max_turns | max_tokens | context_exceeded | refusal. A
    reply cut off at the output limit is completed if it was writing its answer, and max_tokens if it was still thinking
    or calling a tool: the cut-off call is removed, and the whole reply if it has no text."""
    state.pop("context_exceeded", None)
    try:
        reason = agent(prompt, limits={"turns": turns}).stop_reason
    except MaxTokensReachedException:
        last = agent.messages[-1]
        kept = [b for b in last["content"] if not TRUNCATED_TOOL_USE.fullmatch(b.get("text", ""))]
        cut_call, last["content"] = len(kept) < len(last["content"]), kept
        if not any(b.get("text", "").strip() for b in kept):
            agent.messages.pop()
            return "max_tokens"
        return "max_tokens" if cut_call else "completed"
    except ContextWindowOverflowException:  # the inference server's context is shorter (e.g. a training context cap)
        return "context_exceeded"
    except (ClientError, EventLoopException) as e:  # a reply that Bedrock blocks mid-stream
        if "blocked by content filtering policy" not in str(e):
            raise
        return "refusal"
    if state.get("context_exceeded"):
        return "context_exceeded"
    return {"limit_turns": "max_turns", "content_filtered": "refusal"}.get(reason, "completed")


def _force(agent: Agent, state: dict, guard: _Guard, prompt: str, stop: str) -> dict:
    """One more turn with `prompt`, the tools still attached: on the full history or, if that does not fit, on the
    last one that fit. The prompt joins trailing tool results, so that roles keep alternating. -> the reply's message,
    or {} without a reply."""
    guard.max_tokens -= FORCE_MARGIN
    if isinstance(agent.model, OpenAIModel):
        agent.model.update_config(params={**agent.model.get_config()["params"], "max_tokens": guard.max_tokens})
    else:
        agent.model.update_config(max_tokens=guard.max_tokens)
    if stop == "context_exceeded":
        if not guard.fit_len:  # not even the question fits
            return {}
        del agent.messages[guard.fit_len :]
    while True:
        n, last = len(agent.messages), agent.messages[-1]
        if last["role"] == "user":
            last["content"].append({"text": prompt})
            stop = _call(agent, state, None, 1)
        else:
            stop = _call(agent, state, prompt, 1)
        if stop == "refusal" or (stop == "context_exceeded" and guard.fit_len >= n):  # no shorter history to try
            return {}
        if stop != "context_exceeded":
            return next((m for m in agent.messages[n:] if m["role"] == "assistant"), {})
        del agent.messages[guard.fit_len :]


def run_episode(
    config: dict,
    prompt: str,
    tools: list,
    state: dict,
    system_prompt: str | None = None,
    max_turns: int = 40,
    max_tokens: int = MAX_TOKENS,
    max_context: int = MAX_CONTEXT,
    force_prompt: str | None = None,
    force_on: tuple = ("max_turns", "max_tokens", "context_exceeded"),
) -> tuple[str, str, int]:
    """-> (stop: completed | max_turns | max_tokens | context_exceeded | refusal, the final answer text, the model
    turns). With force_prompt, an episode whose stop is in force_on gets one more turn with that prompt, whose reply is
    the answer; `state["forced"]` tells."""
    guard = _Guard(state, max_tokens, max_context)
    agent = Agent(
        model=make_model(config, max_tokens),
        tools=tools,
        system_prompt=system_prompt,
        hooks=[guard],
        context_manager=False,
        callback_handler=None,
    )
    stop = _call(agent, state, prompt, max_turns)
    state["forced"] = bool(force_prompt) and stop in force_on and "infra_error" not in state
    final = (
        agent.messages[-1] if stop in ("completed", "max_tokens") and agent.messages[-1]["role"] == "assistant" else {}
    )
    if state["forced"]:
        final = _force(agent, state, guard, force_prompt, stop)
    if "infra_error" in state:
        raise RuntimeError(f"infrastructure error: {state['infra_error']}")
    text = "".join(b["text"] for b in final.get("content") or [] if "text" in b)
    return stop, text, sum(m["role"] == "assistant" for m in agent.messages)
