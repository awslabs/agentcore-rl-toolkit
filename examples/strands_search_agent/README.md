# Strands search agents

Strands agents for search-heavy benchmarks, evaluated (and for some, trained) with Bedrock AgentCore RL Toolkit. One
package holds the shared web tools (`search_agent/web.py`: the AgentCore Gateway Web Search Tool, a page fetch, and
`visit`, a page summarized toward the agent's goal), the episode loop (`search_agent/episode.py`) and model selection
(`search_agent/model.py`), with one subpackage and Runtime entrypoint per benchmark.

| Benchmark | Task | Entrypoint |
|---|---|---|
| [HSCodeComp](https://github.com/AIDC-AI/Marco-Search-Agent/tree/main/Marco-DeepResearch-Family/HSCodeComp) | Classify an e-commerce product listing into its 10-digit US HTS code | `apps/hscodecomp.py` |
| [SealQA](https://huggingface.co/datasets/vtllms/sealqa) (Seal-Hard) | Answer fact-seeking questions whose web search results conflict or mislead | `apps/sealqa.py` |
| [LiveBrowseComp](https://huggingface.co/datasets/Forival/LiveBrowseComp) | Identify the one entity that a set of obscure clues describes | `apps/livebrowsecomp.py` |

The package contains agent code, prompts, and deployment and training recipes. Public reference data (the HTS tables,
the SealQA and LiveBrowseComp tasks) is downloaded from its upstream source. Training datasets, HSCodeComp's evaluation
tasks and model checkpoints are supplied separately.

## Install

```bash
cd examples/strands_search_agent

uv venv --python 3.12
source .venv/bin/activate
uv pip install -e .
python -m search_agent.hscodecomp.download_hts data/hscodecomp/hts   # the HTS tables, for local runs
```

Run the remaining commands from `examples/strands_search_agent`.

## Create the search gateway

Create an AgentCore Gateway with IAM inbound authorization and a Web Search Tool target, in a
[Region that offers it](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-connector-web-search-tool.html#gateway-target-connector-web-search-tool-availability).
The gateway's service role must trust `bedrock-agentcore.amazonaws.com` and allow `bedrock-agentcore:InvokeGateway`
and `bedrock-agentcore:InvokeWebSearch`
([policy](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-add-target-api-target-config.html#gateway-add-target-api-connector-web-search-service-role)).

```bash
aws bedrock-agentcore-control create-gateway --name search --protocol-type MCP \
  --authorizer-type AWS_IAM --role-arn arn:aws:iam::ACCOUNT_ID:role/GATEWAY_SERVICE_ROLE    # prints the gatewayUrl
aws bedrock-agentcore-control create-gateway-target --gateway-identifier GATEWAY_ID --name web-search \
  --target-configuration '{"mcp": {"connector": {"source": {"connectorId": "web-search", "version": "1.2.0"},
    "configurations": [{"name": "WebSearch", "parameterValues": {"domainFilter": {"exclude": ["huggingface.co"]}}}]}}}' \
  --credential-provider-configurations '[{"credentialProviderType": "GATEWAY_IAM_ROLE"}]'
```

Callers need `bedrock-agentcore:InvokeGateway` on the gateway. The Web Search Tool's
[acceptable use](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-connector-web-search-tool.html#gateway-target-connector-web-search-tool-acceptable-use)
applies to its results.

## HSCodeComp

Given an e-commerce product listing, the agent classifies the product into its 10-digit US HTS code; the reward is 1
if the code matches the gold code, else 0. The system prompt is HSCodeComp's, with the General Rules of
Interpretation (translated from Chinese); 40 turns, 8K output tokens per turn, 128K context. The seven tools
(`tools.py`) are `web_search` (the search gateway), `web_extract`, three tools over the HTS 2025 Revision 15 tables,
and `search_rulings` / `read_ruling`, a BM25 search over a local corpus of CBP rulings. Searches exclude
huggingface.co and the benchmark's repository; an unavailable search gateway fails the rollout.

The image includes the ruling corpus: put `rulings.jsonl` (one CBP ruling per line: `{"number", "date", "tariff":
[10-digit codes], "subject", "text"}`) in `data/hscodecomp/rulings/` first.

```bash
# Run locally (AWS credentials for Bedrock and the gateway)
export SEARCH_GATEWAY_URL=https://GATEWAY_ID.gateway.bedrock-agentcore.REGION.amazonaws.com/mcp
python test_local.py --benchmark hscodecomp --tasks tasks.jsonl --model_id us.anthropic.claude-opus-5 \
  --bedrock_fields '{"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}'

# Deploy with the AgentCore CLI (npm install -g @aws/agentcore), then evaluate
agentcore create --name searchagent --skip-git
cd searchagent
agentcore add runtime --name hscodecomp --language python --network-mode PUBLIC \
  --build-config '{"build":"Container","buildContextPath":"..","dockerfile":"Dockerfile"}' \
  --environment-variables '{"SEARCH_GATEWAY_URL":"https://GATEWAY_ID.gateway.bedrock-agentcore.REGION.amazonaws.com/mcp"}'
agentcore deploy
agentcore status --json | jq -r '.resources[] | select(.resourceType == "runtime" and .name == "hscodecomp") | .arn'
cd ..
cp config.example.toml config.toml        # set agent_arn (the ARN printed above) and the model
python evaluate.py --tasks tasks.jsonl --repeats 4 --exp_id opus5 --max_concurrent 32
```

The runtime's execution role needs `bedrock-agentcore:InvokeGateway` on the gateway and Bedrock model access. For
training or a self-hosted inference server, deploy into a VPC that reaches it (`--network-mode VPC --network-config
...`). The project directory `searchagent/` stays out of the image (`.dockerignore` lists only what the image needs);
see [Deploy an example](../../docs/site/src/content/docs/guides/installation.md#deploy-an-example) for what these
commands create and [Remove a deployment](../../docs/site/src/content/docs/guides/installation.md#remove-a-deployment)
for teardown. `tasks.jsonl` holds one payload per line ([data format](train/verl/README.md#data)); `--base_url`
selects an OpenAI-compatible endpoint (vLLM) instead of a Bedrock model. Records go to
`$TMPDIR/strands_search_agent-evaluations/<exp_id>.jsonl`. To train Qwen3.6-27B, see the
[verl GRPO recipe](train/verl/README.md).

## SealQA

The Seal-Hard split (254 questions) of [SealQA](https://huggingface.co/datasets/vtllms/sealqa): fact-seeking questions
on which web search returns conflicting, noisy or unhelpful results. SealQA publishes no agent harness: the question is
the whole prompt, with no system prompt, and the tools are `search` and `visit` (`tools.py`); 40 turns, 8K output
tokens per turn, 128K context. The reward is the official grader's verdict, with gpt-oss-120b at temperature 0 as the
judge (officially GPT-4o-mini). Searches exclude huggingface.co, and results and pages of the SealQA paper or with the
dataset's canary string are dropped.

```bash
uv pip install -e ".[sealqa]"
python -m search_agent.sealqa.tasks data/sealqa/tasks.jsonl          # all 254 tasks (add 50: the 50-task sample)

# Run locally (AWS credentials for Bedrock and the gateway)
python test_local.py --benchmark sealqa --tasks data/sealqa/tasks.jsonl --model_id us.anthropic.claude-opus-5 \
  --bedrock_fields '{"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}'

# Deploy (in the project created for HSCodeComp, or a new one) and evaluate
cd searchagent
agentcore add runtime --name sealqa --language python --network-mode PUBLIC \
  --build-config '{"build":"Container","buildContextPath":"..","dockerfile":"Dockerfile"}' \
  --environment-variables '{"SEARCH_AGENT_APP":"sealqa","SEARCH_GATEWAY_URL":"https://GATEWAY_ID.gateway.bedrock-agentcore.REGION.amazonaws.com/mcp"}'
agentcore deploy
cd ..
python evaluate.py --agent_arn SEALQA_AGENT_ARN --tasks data/sealqa/tasks.jsonl --repeats 4 --exp_id opus5 \
  --model_id us.anthropic.claude-opus-5 \
  --bedrock_fields '{"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}'
```

The runtime's execution role needs `bedrock-agentcore:InvokeGateway` on the gateway and Bedrock model access for the
agent, the summarizer and the judge. Accuracy on the 50-task sample (1 attempt, on AgentCore Runtime):

| Model | Accuracy |
|---|---|
| Claude Opus 5 (high) | 70% |
| GPT-6 Astra (high) | 74% |

## LiveBrowseComp

[LiveBrowseComp](https://huggingface.co/datasets/Forival/LiveBrowseComp) (arXiv 2605.28721, 335 questions): each
question combines several obscure clues that identify one entity. The paper's protocol (Appendix C): its default
system prompt, `search` and `visit` on the live web, 250 steps, 8K output tokens per turn, 256K context; when the steps
or the context run out, the paper's force-answer prompt gets one more turn. The reward is the official judge (the
BrowseComp grader template with gpt-oss-120b, as in the paper). Searches exclude huggingface.co and the benchmark's
site, and results and pages of its repository and paper, or with its canary string, are dropped. The tasks stay
encrypted, as the dataset publishes them; the agent decrypts them in memory.

```bash
uv pip install -e ".[livebrowsecomp]"
python -m search_agent.livebrowsecomp.tasks data/livebrowsecomp/tasks.jsonl    # all 335 tasks (add 50: the sample)
python test_local.py --benchmark livebrowsecomp --tasks data/livebrowsecomp/tasks.jsonl \
  --model_id us.anthropic.claude-opus-5 \
  --bedrock_fields '{"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}'
```

Deploy and evaluate as for SealQA, with `--name livebrowsecomp` and `"SEARCH_AGENT_APP":"livebrowsecomp"`. Accuracy on
the 50-task sample (1 attempt, on AgentCore Runtime):

| Model | Accuracy |
|---|---|
| Claude Opus 5 (high) | 36% |
| GPT-6 Astra (high) | 48% |

## Layout

```
apps/<benchmark>.py                the Runtime entrypoints: @app.entrypoint returns {"reward": ...}
src/search_agent/web.py            web search through the gateway, page fetch, visit (summarized), blocklists (shared)
src/search_agent/model.py          the invocation's model: OpenAI-compatible endpoint or Bedrock (shared)
src/search_agent/episode.py        the episode: turn limit, context budget, infrastructure errors (shared)
src/search_agent/hscodecomp/
  agent.py                         the Strands agent: system prompt, tools, budget, reward
  tools.py                         the seven tools (leakage control, withholding)
  reward.py                        the scoring
  models.py                        the typed invocation payload
  download_hts.py                  the HTS tables from HSCodeComp's repository (pinned, sha256-checked)
  prompts/                         the system prompt and GRI rules, translated from Chinese
src/search_agent/livebrowsecomp/
  agent.py, tools.py, reward.py    the paper's protocol (force-answer turn), search and visit, the official judge
  models.py, tasks.py              the typed payload (decrypted in memory); the encrypted tasks from Hugging Face
  prompts/                         the paper's system and force-answer prompts, the BrowseComp grader template
src/search_agent/sealqa/
  agent.py, tools.py, reward.py    the agent (no system prompt), search and visit, the official grader
  models.py, tasks.py              the typed payload; the tasks from Hugging Face (pinned revision)
  prompts/grader_template.txt      the official grader template
evaluate.py                        evaluation on AgentCore Runtime
test_local.py                      local run, without AgentCore Runtime
tests/                             the tools' leakage control and withholding (python -m pytest tests)
train/verl/hscodecomp/             rollout settings and the GRPO recipe
```
