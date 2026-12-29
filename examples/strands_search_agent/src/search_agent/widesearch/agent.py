"""WideSearch, the official single-agent protocol (ByteDance-Seed/WideSearch, src/agent/): its English system prompt and
tools; 50 turns, 32K output tokens per turn, 256K context. When the turns run out, the official [Max Step] message gets
one more turn; an episode that runs out of context has no answer. The reward is the official evaluation's item F1
(reward.py)."""

import logging
from pathlib import Path

from search_agent.episode import run_episode
from search_agent.widesearch.models import InvocationRequest
from search_agent.widesearch.reward import WideSearchReward, evaluate
from search_agent.widesearch.tools import make_tools

logger = logging.getLogger(__name__)
reward_fn = WideSearchReward()

SYSTEM_PROMPT = (Path(__file__).parent / "prompts/system_en.md").read_text().strip()
MAX_STEP_MESSAGE = (
    "[Max Step] The tool has been used too many times. Please stop invoking the tool immediately and answer the "
    "user's question."
)
MAX_TURNS = 50
MAX_TOKENS = 32768
MAX_CONTEXT = 262144


def run(payload: dict) -> dict:
    """One episode of the invocation payload -> {reward, metrics, stop, forced, response, turns}."""
    request = InvocationRequest(**payload)
    state = {}
    stop, response_text, turns = run_episode(
        request.config,
        request.question,
        make_tools(state),
        state,
        system_prompt=SYSTEM_PROMPT,
        max_turns=MAX_TURNS,
        max_tokens=MAX_TOKENS,
        max_context=MAX_CONTEXT,
        force_prompt=MAX_STEP_MESSAGE,
        force_on=("max_turns",),
    )
    scores = evaluate(request.task_id, request.question, request.evaluation, request.gold_csv, response_text)
    reward = reward_fn(f1_by_item=scores.f1_by_item)
    logger.info("stop=%s forced=%s reward=%s", stop, state["forced"], reward)
    return {
        "reward": reward,
        "metrics": {"f1_by_row": float(scores.f1_by_row), "success": float(scores.score)},
        "stop": stop,
        "forced": state["forced"],
        "response": response_text,
        "turns": turns,
    }
