"""SealQA's scoring, the official grader (the SealQA Colab; the template is also in the paper's Appendix C):
the judge grades the answer A (correct), B (incorrect) or C (not attempted). A reply that is not exactly one of the
letters (e.g. the word NOT_ATTEMPTED) is not parsed: the judge is asked again, in the same conversation, for the letter
alone, up to MAX_ASKS replies in all, and the re-asks are counted; a judge that never gives a letter fails the episode.
The judge is gpt-oss-120b on Bedrock at temperature 0 (officially GPT-4o-mini). An episode without an answer is C
without a judge call."""

from pathlib import Path

import boto3
from botocore.config import Config

from agentcore_rl_toolkit import RewardFunction

JUDGE = "openai.gpt-oss-120b-1:0"
TEMPLATE = (Path(__file__).parent / "prompts/grader_template.txt").read_text()
GRADES = ("A", "B", "C")
MAX_ASKS = 3
REASK = 'Reply with only the letter of your grade: "A", "B", or "C".'
_bedrock = None


def grade(question: str, gold: str, predicted: str) -> tuple[str, str, int]:
    """-> (A | B | C, the judge's replies, the number of re-asks)."""
    global _bedrock
    if not (predicted or "").strip():
        return "C", "", 0
    if _bedrock is None:
        _bedrock = boto3.client("bedrock-runtime", config=Config(retries={"max_attempts": 8, "mode": "adaptive"}))
    prompt = TEMPLATE.format(question=question, target=gold, predicted_answer=predicted)
    messages, replies = [{"role": "user", "content": [{"text": prompt}]}], []
    for _ in range(MAX_ASKS):
        r = _bedrock.converse(modelId=JUDGE, messages=messages, inferenceConfig={"maxTokens": 4096, "temperature": 0})
        reply = "".join(b["text"] for b in r["output"]["message"]["content"] if "text" in b).strip()
        replies.append(reply)
        if reply in GRADES:
            return reply, "\n---\n".join(replies), len(replies) - 1
        messages += [
            {"role": "assistant", "content": [{"text": reply or "(empty)"}]},
            {"role": "user", "content": [{"text": REASK}]},
        ]
    raise RuntimeError(f"the judge gave no grade letter in {MAX_ASKS} replies: {replies[-1][:200]!r}")


class SealQAReward(RewardFunction):
    def __call__(self, grade: str = "C", **kwargs) -> float:
        """1.0 iff the answer is graded A (correct)."""
        return float(grade == "A")
