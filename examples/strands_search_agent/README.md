# Strands search agents

Strands agents for search-heavy benchmarks, trained with Bedrock AgentCore RL Toolkit. One package holds the shared
web tools (`search_agent/web.py`: the AgentCore Gateway Web Search Tool and a page fetch) and model selection
(`search_agent/model.py`), with one subpackage, Runtime entrypoint and training recipe per benchmark.

| Benchmark | Task | Entrypoint |
|---|---|---|
| [HSCodeComp](https://github.com/AIDC-AI/Marco-Search-Agent/tree/main/Marco-DeepResearch-Family/HSCodeComp) | Classify an e-commerce product listing into its 10-digit US HTS code | `apps/hscodecomp.py` |

The package contains agent code, prompts, and deployment and training recipes. Public reference data (the HTS
tables) is downloaded from its upstream source. Training and evaluation datasets and model checkpoints are supplied
separately.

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

Given an e-commerce product listing (title, attributes, price, category path), the agent classifies the product into
its 10-digit US HTS code. The reward is 1 if the code matches the gold code, else 0. The agent has seven tools
(`tools.py`):
- `web_search`, through the search gateway.
- `web_extract`, an HTTP fetch with text extraction (HTML, PDF, JSON). U.S. Customs rulings come from the CROSS API.
- `get_hs_subcategories`, `get_hs_code_info` and `validate_hs_code`, over the HTS 2025 Revision 15 tables baked into
  the image.
- `search_rulings` and `read_ruling`, a BM25 search over a local corpus of CBP rulings baked into the image.

### Protocol

The system prompt is HSCodeComp's, with the General Rules of Interpretation (`prompts/`, translated from Chinese);
40 turns, 8K output tokens per turn, 128K context, tool output cut at 20,000 characters. There is no forced answer: an
episode that runs out of turns or context has no answer. The reward is HSCodeComp's rule (`reward.py`): the first
`\boxed{...}` with at least 10 characters, compared digit by digit. Leakage control:
searches exclude huggingface.co, and results under github.com/AIDC-AI are dropped. A throttled search is retried with
backoff; an unavailable search gateway fails the rollout.

### Run locally

With AWS credentials for Bedrock and the gateway, and the ruling corpus in `data/hscodecomp/rulings/` (see Deploy):

```bash
export SEARCH_GATEWAY_URL=https://GATEWAY_ID.gateway.bedrock-agentcore.REGION.amazonaws.com/mcp
python test_local.py --benchmark hscodecomp --tasks tasks.jsonl --model_id us.anthropic.claude-opus-5 \
  --bedrock_fields '{"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}'
```

Without `--base_url`, `model_id` is a Bedrock model and `bedrock_fields` its additional request fields (e.g.
`'{"reasoning": {"effort": "high"}}'` for `us.openai.gpt-6-astra`). With `--base_url`, the model is served by an
OpenAI-compatible endpoint (vLLM, or the rollout gateway during training).

### Deploy

The image (`Dockerfile`) includes the ruling corpus: put `rulings.jsonl` (one CBP ruling per line:
`{"number", "date", "tariff": [10-digit codes], "subject", "text"}`) in `data/hscodecomp/rulings/` first.

```bash
uv tool install bedrock-agentcore-starter-toolkit

agentcore configure --entrypoint apps/hscodecomp.py --name strands_search_agent_hscodecomp \
  --requirements-file pyproject.toml --deployment-type container --protocol HTTP \
  --disable-memory --non-interactive
agentcore deploy --agent strands_search_agent_hscodecomp \
  --env SEARCH_GATEWAY_URL=https://GATEWAY_ID.gateway.bedrock-agentcore.REGION.amazonaws.com/mcp
```

The runtime's execution role needs `bedrock-agentcore:InvokeGateway` on the gateway and Bedrock model access for
Bedrock models. For training or a self-hosted inference server, add the VPC flags (`--vpc --subnets ...
--security-groups ...`) of a network that reaches it. Without `SEARCH_GATEWAY_URL`, every rollout that searches fails.

### Evaluate

```bash
cp config.example.toml config.toml        # set agent_arn and the model

python evaluate.py --tasks tasks.jsonl --repeats 4 --exp_id opus5 --max_concurrent 32
```

`tasks.jsonl` holds one payload per line (`{"task_id", "question", "gold"}`; see the
[data format](train/verl/README.md#data)). Records go to `$TMPDIR/strands_search_agent-evaluations/<exp_id>.jsonl`;
the summary line is the mean reward.

To train Qwen3.6-27B and evaluate its checkpoints, see the [verl GRPO recipe](train/verl/README.md).

## Layout

```
apps/hscodecomp.py                 the HSCodeComp Runtime entrypoint: @app.entrypoint returns {"reward": ...}
src/search_agent/web.py            web search through the gateway, page fetch with text extraction (shared)
src/search_agent/model.py          the invocation's model: OpenAI-compatible endpoint or Bedrock (shared)
src/search_agent/hscodecomp/
  agent.py                         the Strands agent: system prompt, tools, budget, reward
  tools.py                         the seven tools (leakage control, withholding)
  reward.py                        the scoring
  models.py                        the typed invocation payload
  download_hts.py                  the HTS tables from HSCodeComp's repository (pinned, sha256-checked)
  prompts/                         the system prompt and GRI rules, translated from Chinese
evaluate.py                        evaluation on AgentCore Runtime
test_local.py                      local run, without AgentCore Runtime
train/verl/hscodecomp/             rollout settings and the GRPO recipe
```
