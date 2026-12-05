# Biomni Research Agent

A tool-calling research agent for six biomedical tasks. It answers each question by querying biomedical databases
and online APIs, and is trained with GRPO on
[SageMaker Training Sessions](../../src/agentcore_rl_toolkit/backends/sagemaker/SETUP.md).

| Task (`task_name`) | Question | Answer |
| --- | --- | --- |
| `lab_bench_dbqa` | Multiple choice over gene sets, interactions, disease evidence, ClinVar and protein records | Option letter |
| `lab_bench_seqqa` | Multiple choice on DNA and protein sequences: ORFs, primers, digests, cloning | Option letter |
| `screen_gene_retrieval` | The candidate gene that is a hit in a described CRISPR screen | Gene symbol |
| `gwas_causal_gene_gwas_catalog` | The causal gene at a GWAS locus, from the GWAS Catalog and Open Targets | Gene symbol |
| `gwas_causal_gene_opentargets` | The causal gene at a GWAS locus, from Open Targets | Gene symbol |
| `gwas_variant_prioritization` | The most likely causal variant among candidates, from Open Targets | rsID |

The agent runs on AgentCore Runtime. Its tools run in a separate tool service, one process per task family
(`dbqa`, `seqqa`, `screen`, `gwas`), on a CPU instance that holds the environment data and your NCBI API keys:

```
trainer / caller ──> AgentCore Runtime (rl_app.py): episode loop ──> model (base_url in _config)
                                     └──> tool service (tool_service.py) ──> environment data, NCBI, UniProt, Ensembl,
                                                                              Open Targets, ...
```

The reward is 1 when the final answer, in its canonical form, matches the label, and 0 otherwise.

## Results

Results of a GRPO run on SageMaker Training Sessions, best evaluated checkpoint. Qwen3.6-27B, thinking off,
pass@1 over 8 samples per question:

| Model | dbqa | seqqa | screen | GWAS Catalog | OT causal gene | OT variant | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.6-27B | 0.715 | 0.625 | 0.720 | 0.607 | 0.553 | 0.259 | 0.580 |
| + LoRA r32, step 30 | 0.895 | 0.850 | 0.902 | 0.667 | 0.722 | 0.573 | 0.768 |

## Install

Use Python 3.12. From this directory:

```bash
uv sync
```

## Prepare the environment data

```bash
uv run python prepare_data.py --out data
```

The script downloads about 2.9 GB of public releases into `data/raw/` (delete it afterwards) and builds about 7.9 GB
of environment data under `data/`; `--only <step>` reruns one step. The tools read:

- from `data/`: GWAS Catalog 2026-03-17, BioGRID ORCS 2.0.18, gene sets, interactions, disease evidence,
  ClinVar 2026-09, Ensembl 116 gene lookups, xrefs and sequences, and Monarch KG 2026-08-20 entities;
- online: STRING 12.0, and at the source's current release Open Targets, NCBI, UniProt, InterPro, gnomAD, UCSC,
  JASPAR, ReMap, QuickGO, KEGG, Reactome, Ensembl variation, overlap and seqqa queries, and the other Monarch
  routes.

Every tool result is recorded in the rollout. To pin Open Targets, serve release 26.06 on the tool-service instance
with the official [standalone deployment](https://github.com/opentargets/platform-deployment-standalone), its
published ports bound to `127.0.0.1`, and set
`OPEN_TARGETS_GRAPHQL_URL=http://127.0.0.1:8081/api/v4/graphql OPEN_TARGETS_RELEASE=26.06`: the first query then
fails unless the endpoint serves that release.

## Start the tool services

On the CPU instance, with the environment data in `data/` (or set `BIOMNI_DATA_DIR`) and your
[NCBI API keys](https://support.nlm.nih.gov/kbArticle/?pn=KA-05317), comma-separated:

```bash
export NCBI_API_KEYS=KEY1,KEY2
uv run python tool_service.py dbqa   --port 8101 &
uv run python tool_service.py seqqa  --port 8102 &
uv run python tool_service.py screen --port 8103 &
uv run python tool_service.py gwas   --port 8104 &
```

Each service binds to `127.0.0.1` by default. For the Runtime, start them with `--host <the instance's private IP>`
and allow TCP 8101–8104 only from the Runtime's security group.

## Run the agent

Point the agent at the tool services and start it locally:

```bash
export TOOL_SERVICE_DBQA=http://127.0.0.1:8101 TOOL_SERVICE_SEQQA=http://127.0.0.1:8102 \
       TOOL_SERVICE_SCREEN=http://127.0.0.1:8103 TOOL_SERVICE_GWAS=http://127.0.0.1:8104
uv run python rl_app.py
```

From another terminal, send a task. `_config` names an OpenAI-compatible server for the model, here Qwen3.6-27B
served by vLLM with tool calling enabled; to run a trained checkpoint, serve the base model with its LoRA adapter
and set `model_id` to the adapter's name:

```bash
curl -X POST http://127.0.0.1:8080/invocations -H "Content-Type: application/json" -d '{
  "task_name": "gwas_variant_prioritization",
  "prompt": "<question>",
  "answer": "<label, optional>",
  "_config": {"base_url": "http://127.0.0.1:8000/v1", "model_id": "Qwen/Qwen3.6-27B"}
}'
```

The response holds `reward`, the parsed `answer` and the final `response`. The agent sets its own sampling
(temperature 0.7, top-p 0.8, top-k 20, thinking off) and 8,192 output tokens per turn in a 64K context.

## Deploy to AgentCore Runtime

The Runtime must be in VPC mode, in a network that reaches the tool services and the training host:

Run from `examples/biomni_research_agent` with the [AgentCore CLI](../../docs/site/src/content/docs/guides/installation.md#install-the-deployment-cli):

```bash
agentcore create --name biomni --skip-git
cd biomni
agentcore add runtime --name biomni_research_agent --language python \
  --network-mode VPC \
  --network-config '{"vpcId":"vpc-xxxxxxxxxxxxxxxxx","subnets":["subnet-xxxxxxxxxxxxxxxxx"],"securityGroups":["sg-xxxxxxxxxxxxxxxxx"]}' \
  --environment-variables '{"TOOL_SERVICE_DBQA":"http://TOOL_HOST:8101","TOOL_SERVICE_SEQQA":"http://TOOL_HOST:8102","TOOL_SERVICE_SCREEN":"http://TOOL_HOST:8103","TOOL_SERVICE_GWAS":"http://TOOL_HOST:8104"}' \
  --build-config '{"build":"Container","buildContextPath":"..","dockerfile":"Dockerfile"}'
agentcore deploy
agentcore status --json | jq -r '.resources[] | select(.resourceType == "runtime" and .name == "biomni_research_agent") | .arn'
cd ..   # back to the example directory
```

Use the Runtime ARN that the `agentcore status --json` command above prints as `agent_runtime_arn` in `config.yaml`.
The project directory `biomni/` is excluded from the image by the example's `.dockerignore`. In VPC mode the image also builds in those subnets, so they need outbound access for dependencies. See [Deploy an example](../../docs/site/src/content/docs/guides/installation.md#deploy-an-example) for what these commands create and [Remove a deployment](../../docs/site/src/content/docs/guides/installation.md#remove-a-deployment) for teardown.

## Train

Training rows are payloads with `task_name`, `prompt` and `answer`, in a Parquet file with a `payload` column:

```python
import pandas as pd

pd.DataFrame({"payload": [{"task_name": "lab_bench_seqqa", "prompt": "...", "answer": "C"}]}).to_parquet("train.parquet")
```

Follow the [SageMaker backend setup](../../src/agentcore_rl_toolkit/backends/sagemaker/SETUP.md) for the training
environment and AWS resources. On an EC2 instance in the Runtime's VPC, whose security group allows the gateway port
only from the Runtime's security group:

```bash
cp config.example.yaml config.yaml   # fill in the AWS resources, agent_runtime_arn and dataset_path
python -m agentcore_rl_toolkit.backends.sagemaker.train_grpo --config config.yaml
```

`config.example.yaml` sets LoRA rank 32 / alpha 64, batch 64 questions × 8 rollouts,
learning rate 5e-5, PPO loss, one epoch, thinking off, 64K context.
