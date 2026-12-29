"""LiveBrowseComp, the paper's protocol (arXiv 2605.28721, Appendix C): its default system prompt, answer in
<answer></answer>; 250 steps, 8K output tokens per turn, 256K context. When the steps or the context run out, the
paper's force-answer prompt gets one more turn. The reward is the official judge's verdict (reward.py)."""

import logging
from pathlib import Path

from search_agent.episode import run_episode
from search_agent.livebrowsecomp.models import InvocationRequest
from search_agent.livebrowsecomp.reward import LiveBrowseCompReward, judge
from search_agent.livebrowsecomp.tools import make_tools

logger = logging.getLogger(__name__)
reward_fn = LiveBrowseCompReward()

PROMPTS = Path(__file__).parent / "prompts"
SYSTEM_PROMPT = (PROMPTS / "system_default.md").read_text().strip()
FORCED_ANSWER = (PROMPTS / "force_answer.md").read_text().strip()
MAX_TURNS = 250
MAX_CONTEXT = 262144


def run(payload: dict) -> dict:
    """One episode of the invocation payload -> {reward, stop, forced, judge, response, turns}."""
    request = InvocationRequest(**payload)
    state = {}
    stop, response_text, turns = run_episode(
        request.config,
        request.question,
        make_tools(state),
        state,
        system_prompt=SYSTEM_PROMPT,
        max_turns=MAX_TURNS,
        max_context=MAX_CONTEXT,
        force_prompt=FORCED_ANSWER,
    )
    correct, judge_reply = judge(request.question, response_text, request.gold)
    reward = reward_fn(correct=correct)
    logger.info("stop=%s forced=%s reward=%s", stop, state["forced"], reward)
    return {
        "reward": reward,
        "stop": stop,
        "forced": state["forced"],
        "judge": judge_reply,
        "response": response_text,
        "turns": turns,
    }
