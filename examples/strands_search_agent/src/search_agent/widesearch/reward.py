"""WideSearch's scoring, the official evaluation (official_eval/): the response's Markdown table is aligned with the
gold table by primary key and scored per row and per item. The reward is item F1, the official primary metric; row F1
and success (the whole table correct) are reported too. A judge that fails fails the episode; a response without a
readable table scores 0."""

import copy
from io import StringIO

import pandas as pd

from agentcore_rl_toolkit import RewardFunction
from search_agent.widesearch.official_eval import llm
from search_agent.widesearch.official_eval.data_loader import WideSearchQuery, WideSearchResponse
from search_agent.widesearch.official_eval.evaluation import EvaluationResult, evaluate_single_query
from search_agent.widesearch.official_eval.utils import norm_column


def evaluate(task_id: str, query: str, evaluation: dict, gold_csv: str, response: str) -> EvaluationResult:
    """The gold columns are normalized and restricted to evaluation["required"], as in the official data loader."""
    answer = pd.read_csv(StringIO(gold_csv))
    answer.columns = [norm_column(c.strip()) for c in answer.columns]
    q = WideSearchQuery(task_id, query, copy.deepcopy(evaluation), answer[evaluation["required"]], "en")
    llm.failure.error = None
    result = evaluate_single_query(q, WideSearchResponse(task_id, response or ""))
    if llm.failure.error is not None:
        raise RuntimeError(f"the judge failed: {llm.failure.error}")
    return result


class WideSearchReward(RewardFunction):
    def __call__(self, f1_by_item: float = 0.0, **kwargs) -> float:
        """Item F1 of the response's table."""
        return float(f1_by_item)
