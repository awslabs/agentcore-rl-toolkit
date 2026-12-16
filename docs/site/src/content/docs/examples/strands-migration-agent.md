---
title: Strands MigrationBench Agent
description: An RL-trainable code-migration agent that upgrades Java 8 projects to Java 17 using shell and file read, write and edit tools.
---

An RL-trainable code-migration agent that upgrades Java 8 projects
to Java 17, as introduced in
[MigrationBench](https://github.com/amazon-science/MigrationBench).
Given a repo URI, the agent iteratively edits `pom.xml` and source
files with `shell`, `read`, `write` and `edit` tools until `mvn clean verify` passes
on Java 17 and the test suite is preserved.

Built on the official
[JavaMigrationAgent](https://github.com/amazon-science/JavaMigration/tree/main/java_migration_agent)
baseline, rewired to use open-source LLMs through Strands.

## Quickstart

```bash
# Prerequisite: Java 17 + Maven 3.9.6 installed (see full README)
cd examples/strands_migration_agent
uv venv --python 3.13 && source .venv/bin/activate
uv pip install -e .

# Preprocess 2 repos as a smoke test
python preprocess.py --s3-bucket-name my-migration-bench-data \
    --max-repos-per-split 2 --skip-s3-sync

# Start the RL app (needs a local vLLM server running on :4000)
uvicorn rl_app:app --port 8080 --reload
```

Deploy using the commands in the
[Migration README](https://github.com/awslabs/agentcore-rl-toolkit/blob/main/examples/strands_migration_agent/README.md#deploy-to-agentcore),
then evaluate with `evaluate.py`.

## What's in the example

- **`rl_app.py`** — the rollout entrypoint; loads the target repo
  from S3, sets up the Maven env, runs the agent with dynamically
  composed tools.
- **`reward.py`** — `MigrationReward`: build success + test-case
  preservation vs. the original commit.
- **`preprocess.py`** — convert the MigrationBench dataset into
  per-repo tarballs + metadata + JSONL rollout requests.
- **`evaluate.py`** — batch evaluation on MigrationBench.
- **`Dockerfile`** — Java, Maven, and agent dependencies.
- **`config.example.toml`** — Runtime ARN and evaluation settings.
- **`models.py`**, **`utils.py`**, **`eval_utils.py`** — shared
  helpers (S3 fetch, Maven setup, build verification).

For Java/Maven install, the CodeArtifact Maven
mirror (avoids Maven Central rate limits), and full evaluation
config, see the
[full README on GitHub](https://github.com/awslabs/agentcore-rl-toolkit/blob/main/examples/strands_migration_agent/README.md).

For GRPO training, see the
[verl recipes](https://github.com/awslabs/agentcore-rl-toolkit/tree/main/examples/strands_migration_agent/train/verl).
