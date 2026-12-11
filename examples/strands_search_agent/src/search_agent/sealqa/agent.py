"""SealQA: the question is the whole prompt, with no system prompt (SealQA publishes no agent harness); the reward is
the official grader's verdict (reward.py)."""

import logging

from search_agent.episode import run_episode
from search_agent.sealqa.models import InvocationRequest
from search_agent.sealqa.reward import SealQAReward, grade
from search_agent.sealqa.tools import make_tools

logger = logging.getLogger(__name__)
reward_fn = SealQAReward()


def run(payload: dict) -> dict:
    """One episode of the invocation payload -> {reward, stop, grade, judge, response, turns}."""
    request = InvocationRequest(**payload)
    state = {}
    stop, response_text, turns = run_episode(request.config, request.question, make_tools(state), state)
    verdict, judge_reply = grade(request.question, request.gold, response_text)
    reward = reward_fn(grade=verdict)
    logger.info("stop=%s grade=%s reward=%s", stop, verdict, reward)
    return {
        "reward": reward,
        "stop": stop,
        "grade": verdict,
        "judge": judge_reply,
        "response": response_text,
        "turns": turns,
    }
