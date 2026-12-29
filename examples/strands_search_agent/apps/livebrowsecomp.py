"""LiveBrowseComp entrypoint on AgentCore Runtime (search_agent.livebrowsecomp.agent.run)."""

import logging

from search_agent.livebrowsecomp.agent import run

from agentcore_rl_toolkit import AgentCoreRuntimeApp

logging.basicConfig(level=logging.INFO)
app = AgentCoreRuntimeApp()


@app.entrypoint
def invoke_agent(payload: dict):
    return run(payload)


if __name__ == "__main__":
    app.run()
