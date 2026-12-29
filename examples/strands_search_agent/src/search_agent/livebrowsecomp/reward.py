"""LiveBrowseComp's scoring, the official judge (arXiv 2605.28721, Appendix B): the BrowseComp grader template
(prompts/judge_template.txt, from openai/simple-evals@652c89d, MIT) with gpt-oss-120b on Bedrock, as in the paper.
The verdict is the template's `correct: yes|no`, in any case and with or without Markdown (**correct:** Yes), the last
one if the reasoning has another. A reply without one is asked again, up to MAX_ASKS replies in all; a judge that never
gives a verdict fails the episode. An episode without an answer is incorrect without a judge call."""

import re
from pathlib import Path

import boto3
from botocore.config import Config

from agentcore_rl_toolkit import RewardFunction

JUDGE = "openai.gpt-oss-120b-1:0"
TEMPLATE = (Path(__file__).parent / "prompts/judge_template.txt").read_text()
VERDICT = re.compile(r"\bcorrect\W*:\W*(yes|no)\b", re.I)
MAX_ASKS = 5
_bedrock = None


def judge(question: str, response: str, gold: str) -> tuple[bool, str]:
    """-> (correct, the judge's reply)."""
    global _bedrock
    if not (response or "").strip():
        return False, ""
    if _bedrock is None:
        _bedrock = boto3.client("bedrock-runtime", config=Config(retries={"max_attempts": 8, "mode": "adaptive"}))
    prompt = TEMPLATE.format(question=question, response=response, correct_answer=gold)
    reply = ""
    for _ in range(MAX_ASKS):
        r = _bedrock.converse(
            modelId=JUDGE,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"maxTokens": 4096},
        )
        reply = "".join(b["text"] for b in r["output"]["message"]["content"] if "text" in b).strip()
        if verdicts := VERDICT.findall(reply):
            return verdicts[-1].lower() == "yes", reply
    raise RuntimeError(f"the judge gave no verdict in {MAX_ASKS} replies: {reply[:200]!r}")


class LiveBrowseCompReward(RewardFunction):
    def __call__(self, correct: bool = False, **kwargs) -> float:
        """1.0 iff the judge finds the answer correct."""
        return float(correct)
