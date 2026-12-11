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
tests/                             the tools' leakage control and withholding (python -m pytest tests)
train/verl/hscodecomp/             rollout settings and the GRPO recipe
```
