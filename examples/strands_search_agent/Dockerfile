# One image for the agents; SEARCH_AGENT_APP (a module of apps/, default hscodecomp) selects the entrypoint. Build from
# examples/strands_search_agent; data/ holds the benchmarks' data the image needs (its README section says what).
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim
WORKDIR /app

ENV UV_SYSTEM_PYTHON=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_NO_PROGRESS=1 \
    PYTHONUNBUFFERED=1 \
    AWS_REGION=us-west-2 \
    AWS_DEFAULT_REGION=us-west-2 \
    BYPASS_TOOL_CONSENT=true \
    STRANDS_NON_INTERACTIVE=true \
    HTS_DATA_DIR=/app/data/hscodecomp/hts \
    HSCODECOMP_RULINGS_DIR=/app/data/hscodecomp/rulings

COPY pyproject.toml README.md ./
COPY src/ src/
RUN uv pip install ".[widesearch]" aws-opentelemetry-distro==0.22.0

# The HTS tables (about 23 MB), pinned and sha256-checked
RUN python -m search_agent.hscodecomp.download_hts /app/data/hscodecomp/hts
COPY data/ data/
COPY apps/ apps/

RUN useradd -m -u 1000 bedrock_agentcore && \
    chown -R bedrock_agentcore:bedrock_agentcore /app
USER bedrock_agentcore

EXPOSE 8080

CMD ["sh", "-c", "exec opentelemetry-instrument python -m apps.${SEARCH_AGENT_APP:-hscodecomp}"]
