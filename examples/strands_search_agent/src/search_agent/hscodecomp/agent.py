"""HSCodeComp: classify an e-commerce product listing into its 10-digit US HTS code; the reward is the 10-digit
match."""

import logging
from pathlib import Path

from search_agent.episode import run_episode
from search_agent.hscodecomp.models import InvocationRequest
from search_agent.hscodecomp.reward import HSCodeReward, prefix_matches
from search_agent.hscodecomp.tools import make_tools

logger = logging.getLogger(__name__)
reward_fn = HSCodeReward()

PROMPTS = Path(__file__).parent / "prompts"
SYSTEM_PROMPT = (PROMPTS / "hscode_system.md").read_text() + "\n\n" + (PROMPTS / "gri_rules.md").read_text()


def run(payload: dict) -> dict:
    """One episode of the invocation payload -> {reward, stop, prefix_matches, response, turns}."""
    request = InvocationRequest(**payload)
    state = {}
    tools = make_tools(state, request.withhold)
    stop, response_text, turns = run_episode(request.config, request.question, tools, state, SYSTEM_PROMPT)
    reward = reward_fn(response_text=response_text, gold=request.gold)
    logger.info("stop=%s reward=%s", stop, reward)
    return {
        "reward": reward,
        "stop": stop,
        "prefix_matches": prefix_matches(response_text, request.gold),
        "response": response_text,
        "turns": turns,
    }
