"""The episode shared by the agents: one Strands agent run under a turn limit and a context budget.

The budget is the same for every model (prompt + maximum output, the vLLM rule), whatever its own window. There is no
forced answer: an episode that runs out of turns or context has none. A tool's infrastructure error (recorded in
`state["infra_error"]`) ends the episode and fails the rollout instead of the model continuing without the tool.
"""

from strands import Agent
from strands.hooks import BeforeModelCallEvent, HookProvider
from strands.types.exceptions import ContextWindowOverflowException, MaxTokensReachedException

from search_agent.model import make_model

MAX_TOKENS = 8192
MAX_CONTEXT = 131072


class _Guard(HookProvider):
    """Cancels the next model call after an infrastructure error, or when its prompt plus max_tokens exceeds
    max_context."""

    def __init__(self, state: dict, max_tokens: int, max_context: int):
        self.state, self.max_tokens, self.max_context = state, max_tokens, max_context

    def register_hooks(self, registry, **_):
        registry.add_callback(BeforeModelCallEvent, self._before)

    def _before(self, event):
        if "infra_error" in self.state:
            event.cancel = True
        elif (event.projected_input_tokens or 0) + self.max_tokens > self.max_context:
            self.state["context_exceeded"] = True
            event.cancel = True


def run_episode(
    config: dict,
    prompt: str,
    tools: list,
    state: dict,
    system_prompt: str | None = None,
    max_turns: int = 40,
    max_tokens: int = MAX_TOKENS,
    max_context: int = MAX_CONTEXT,
) -> tuple[str, str, int]:
    """-> (stop: completed | max_turns | context_exceeded | refusal, the final answer text, the model turns)."""
    agent = Agent(
        model=make_model(config, max_tokens),
        tools=tools,
        system_prompt=system_prompt,
        hooks=[_Guard(state, max_tokens, max_context)],
        context_manager=False,
        callback_handler=None,
    )
    try:
        reason = agent(prompt, limits={"turns": max_turns}).stop_reason
    except MaxTokensReachedException:  # a reply cut off at the output limit is the answer, as written
        reason = "end_turn"
    except ContextWindowOverflowException:  # the inference server's context is shorter (e.g. a training context cap)
        state["context_exceeded"] = True
        reason = None
    if "infra_error" in state:
        raise RuntimeError(f"infrastructure error: {state['infra_error']}")
    if state.get("context_exceeded"):
        stop = "context_exceeded"
    else:  # content_filtered: the model refused: no answer
        stop = {"limit_turns": "max_turns", "content_filtered": "refusal"}.get(reason, "completed")
    final = agent.messages[-1] if stop == "completed" and agent.messages[-1]["role"] == "assistant" else {}
    text = "".join(b["text"] for b in final.get("content") or [] if "text" in b)
    return stop, text, sum(m["role"] == "assistant" for m in agent.messages)
