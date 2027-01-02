import logging
import time

from dotenv import load_dotenv
from models import InvocationRequest
from reward import OfficeBenchReward
from strands import Agent
from strands.agent.conversation_manager import NullConversationManager
from strands.models import BedrockModel
from strands.models.openai import OpenAIModel
from strands.vended_tools import make_shell
from tools import ALL_TOOLS
from utils import add_grading_files, load_task_from_s3, setup_testbed

from agentcore_rl_toolkit import AgentCoreRuntimeApp

# 900 s per command, the default of the strands_tools shell this replaces (SHELL_DEFAULT_TIMEOUT)
shell = make_shell(default_timeout=900)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = AgentCoreRuntimeApp()

load_dotenv()

SYSTEM_PROMPT = (
    "You are an AI office assistant for user {username}. "
    "Today is {date} ({weekday}). The current time is {time}.\n\n"
    "Help solve the office task using the available tools.\n"
    "Task files are in /testbed/data/. Calendar files are in /testbed/calendar/. "
    "Email files are in /testbed/emails/.\n\n"
    "Important:\n"
    "- Use absolute paths starting with /testbed/ for all file operations.\n"
    "- When creating new files, place them under /testbed/data/ unless specified otherwise.\n"
    "- When the task is complete, stop calling tools and summarize what you did."
)

reward_fn = OfficeBenchReward()


@app.entrypoint
def invoke_agent(payload: dict):
    rollout_config = payload.get("_config", {})
    api_key = rollout_config.get("api_key") or "EMPTY"

    # Choose model based on config
    if rollout_config.get("base_url"):
        model = OpenAIModel(
            client_args={"api_key": api_key, "base_url": rollout_config["base_url"]},
            model_id=rollout_config["model_id"],
            params=rollout_config.get("sampling_params", {}),
        )
    else:
        sampling = rollout_config.get("sampling_params", {})
        bedrock_kwargs = {
            "model_id": rollout_config.get("model_id", "us.anthropic.claude-sonnet-5-5"),
            "temperature": sampling.get("temperature"),
            "top_p": sampling.get("top_p"),
            "max_tokens": sampling.get("max_tokens"),
        }
        thinking_budget = sampling.get("thinking_budget")
        if thinking_budget:
            bedrock_kwargs["additional_request_fields"] = {
                "thinking": {"type": "enabled", "budget_tokens": int(thinking_budget)}
            }
        model = BedrockModel(**bedrock_kwargs)

    request = InvocationRequest(**payload)

    # Load task config from S3
    start_time = time.time()
    task_config = load_task_from_s3(request.task_uri)
    logger.info(f"Loaded task config from {request.task_uri} (took {time.time() - start_time:.2f}s)")

    # Setup testbed directory
    start_time = time.time()
    setup_testbed(request.testbed_uri)
    logger.info(f"Testbed setup complete (took {time.time() - start_time:.2f}s)")

    # Build system prompt with task context
    system_prompt = SYSTEM_PROMPT.format(
        username=task_config.get("username", "User"),
        date=task_config.get("date", "unknown"),
        weekday=task_config.get("weekday", "unknown"),
        time=task_config.get("time", "unknown"),
    )

    agent = Agent(
        model=model,
        tools=[shell, *ALL_TOOLS],
        system_prompt=system_prompt,
        conversation_manager=NullConversationManager(),
    )

    # Run agent on the task
    user_input = task_config["task"]
    logger.info(f"Task: {user_input}")

    response = agent(user_input)
    # Join the text blocks instead of indexing content[0]: with thinking on (the default
    # on Claude Sonnet 5.5), Strands surfaces a leading reasoningContent block.
    content = response.message.get("content") or []
    response_text = "".join(block["text"] for block in content if "text" in block)
    logger.info(f"Agent response: {response_text}")

    # Collect full conversation history
    messages = [{"role": msg.get("role", "unknown"), "content": msg.get("content", [])} for msg in agent.messages]

    # Evaluate reward
    add_grading_files(request.testbed_uri)
    reward = reward_fn(
        testbed_dir="/testbed",
        evaluation_config=task_config["evaluation"],
    )
    logger.info(f"Reward: {reward}")

    return {
        "messages": messages,
        "reward": reward,
    }


if __name__ == "__main__":
    app.run()
