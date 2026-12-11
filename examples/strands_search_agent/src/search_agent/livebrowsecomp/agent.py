"""LiveBrowseComp, the paper's protocol (arXiv 2605.28721, Appendix C): its default system prompt, answer in
<answer></answer>; 250 steps, 8K output tokens per turn, 256K context. When the steps or the context run out, the
paper's force-answer prompt gets one more turn. The reward is the official judge's verdict (reward.py)."""

import logging
import re
from pathlib import Path

from botocore.exceptions import ClientError
from strands import Agent
from strands.hooks import BeforeModelCallEvent, HookProvider
from strands.models.openai import OpenAIModel
from strands.types.exceptions import EventLoopException, MaxTokensReachedException

from search_agent.livebrowsecomp.models import InvocationRequest
from search_agent.livebrowsecomp.reward import LiveBrowseCompReward, judge
from search_agent.livebrowsecomp.tools import make_tools
from search_agent.model import make_model

logger = logging.getLogger(__name__)
reward_fn = LiveBrowseCompReward()

PROMPTS = Path(__file__).parent / "prompts"
SYSTEM_PROMPT = (PROMPTS / "system_default.md").read_text().strip()
FORCED_ANSWER = (PROMPTS / "force_answer.md").read_text().strip()
MAX_TURNS = 250
MAX_TOKENS = 8192
MAX_CONTEXT = 262144
FORCE_MARGIN = 512  # output tokens a forced reply gives up, so its longer prompt still fits
# what Strands writes in place of a tool call cut off at the output limit
TRUNCATED_TOOL_USE = re.compile(
    r"The selected tool .+'s tool use was incomplete due to maximum token limits being reached\."
)


class _Guard(HookProvider):
    """search_agent.episode's guard, which also records the history length of the last call that fit (for the forced
    reply) and follows the current output limit."""

    def __init__(self, state: dict):
        self.state = state

    def register_hooks(self, registry, **_):
        registry.add_callback(BeforeModelCallEvent, self._before)

    def _before(self, event):
        if "infra_error" in self.state:
            event.cancel = True
        elif (event.projected_input_tokens or 0) + self.state.get("max_tokens", MAX_TOKENS) > MAX_CONTEXT:
            self.state["context_exceeded"] = True
            event.cancel = True
        else:
            self.state["fit_len"] = len(event.agent.messages)


def set_max_tokens(agent: Agent, state: dict, n: int):
    state["max_tokens"] = n
    if isinstance(agent.model, OpenAIModel):
        agent.model.update_config(params={**agent.model.get_config().get("params", {}), "max_tokens": n})
    else:
        agent.model.update_config(max_tokens=n)


def call(agent: Agent, prompt: str | None, turns: int) -> str:
    """agent(prompt) for up to `turns` turns -> its stop reason. A reply cut off at the output limit stays in the
    history as written, without its truncated tool calls; a reply Bedrock blocks mid-stream is a refusal."""
    try:
        return agent(prompt, limits={"turns": turns}).stop_reason
    except (ClientError, EventLoopException) as e:  # the Bedrock error, as such or wrapped by the event loop
        if "blocked by content filtering policy" not in str(e):
            raise
        return "content_filtered"
    except MaxTokensReachedException:
        last = agent.messages[-1]
        last["content"] = [b for b in last["content"] if not TRUNCATED_TOOL_USE.fullmatch(b.get("text", ""))]
        if not last["content"]:
            agent.messages.pop()
        return "max_tokens"


def run_turns(agent: Agent, state: dict, prompt: str, turns: int) -> str:
    """-> completed | max_turns | max_tokens | context_exceeded | refusal. A reply cut off at the output limit counts
    as the reply (completed); a turn cut off before any text is max_tokens. After context_exceeded, the history is back
    at the last call that fit."""
    reason = call(agent, prompt, turns)
    if state.pop("context_exceeded", False):
        del agent.messages[state["fit_len"] :]
        return "context_exceeded"
    if reason == "max_tokens":
        return "completed" if agent.messages[-1]["role"] == "assistant" else "max_tokens"
    return {"limit_turns": "max_turns", "content_filtered": "refusal"}.get(reason, "completed")


def force_reply(agent: Agent, state: dict, prompt: str):
    """`prompt`, then one more turn with the tools attached, on the full history or, if that does not fit, on the
    last history that fit. The prompt joins trailing tool results, so roles keep alternating."""
    set_max_tokens(agent, state, MAX_TOKENS - FORCE_MARGIN)
    for _ in range(2):
        n = len(agent.messages)
        last = agent.messages[-1]
        if last["role"] == "user":
            last["content"].append({"text": prompt})
            call(agent, None, 1)
        else:
            call(agent, prompt, 1)
        if not state.pop("context_exceeded", False):
            break
        del agent.messages[state["fit_len"] :]
        if state["fit_len"] >= n:  # no older history to fall back to
            break
    set_max_tokens(agent, state, MAX_TOKENS)


def run(payload: dict) -> dict:
    """One episode of the invocation payload -> {reward, stop, forced, judge, response, turns}."""
    request = InvocationRequest(**payload)
    state = {}
    agent = Agent(
        model=make_model(request.config, MAX_TOKENS),
        tools=make_tools(state),
        system_prompt=SYSTEM_PROMPT,
        hooks=[_Guard(state)],
        context_manager=False,
        callback_handler=None,
    )
    stop = run_turns(agent, state, request.question, MAX_TURNS)
    forced = stop in ("max_turns", "max_tokens", "context_exceeded") and "infra_error" not in state
    if forced:
        force_reply(agent, state, FORCED_ANSWER)
    if "infra_error" in state:
        raise RuntimeError(f"infrastructure error: {state['infra_error']}")
    final = {} if stop == "refusal" else next((m for m in reversed(agent.messages) if m["role"] == "assistant"), {})
    response_text = "".join(b["text"] for b in final.get("content") or [] if "text" in b).strip()
    correct, judge_reply = judge(request.question, response_text, request.gold)
    reward = reward_fn(correct=correct)
    logger.info("stop=%s forced=%s reward=%s", stop, forced, reward)
    return {
        "reward": reward,
        "stop": stop,
        "forced": forced,
        "judge": judge_reply,
        "response": response_text,
        "turns": sum(m["role"] == "assistant" for m in agent.messages),
    }
