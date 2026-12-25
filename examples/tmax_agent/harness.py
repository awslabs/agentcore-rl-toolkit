"""Run mini-swe-agent with commands executed in an AgentCore sandbox."""

import math
import time

from litellm import ContextWindowExceededError
from minisweagent.agents.default import DefaultAgent
from minisweagent.config import builtin_config_dir, get_config_from_spec
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.litellm_model import LitellmModel
from opentelemetry import trace

from agentcore_rl_toolkit.sandbox import ExecTimeoutError

tracer = trace.get_tracer("tmax_agent")


def remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("Agent time budget exhausted")
    return seconds


class SandboxEnvironment(LocalEnvironment):
    def __init__(self, sandbox, deadline, **kwargs):
        super().__init__(**kwargs)
        self.sandbox = sandbox
        self.deadline = deadline
        platform = self.execute({"command": "uname -s; uname -r; uname -v; uname -m"})
        # The image's shell startup may append lines on stderr; uname's stdout comes first.
        lines = (platform["output"].splitlines() + [""] * 4)[:4]
        self.platform = dict(zip(("system", "release", "version", "machine"), lines, strict=True))

    def execute(self, action, cwd="", *, timeout=None):
        with tracer.start_as_current_span("tmax.exec", attributes={"tmax.command": action["command"]}) as span:
            try:
                result = self.sandbox.exec(
                    ["/bin/bash", "-c", action["command"]],
                    cwd=cwd or self.config.cwd or None,
                    env=self.config.env,
                    timeout=math.ceil(min(timeout or self.config.timeout, remaining(self.deadline))),
                )
            except ExecTimeoutError as exc:
                result = exc.result
            span.set_attributes(
                {
                    "tmax.exit_code": result.exit_code,
                    "tmax.timed_out": result.timed_out,
                    "tmax.output": result.stdout + result.stderr,
                }
            )
        output = {
            "output": result.stdout + result.stderr,
            "returncode": result.exit_code,
            "exception_info": "Command timed out" if result.timed_out else "",
            "extra": {
                "timed_out": result.timed_out,
                "stdout_truncated": result.stdout_truncated,
                "stderr_truncated": result.stderr_truncated,
            },
        }
        self._check_finished(output)
        return output

    def get_template_vars(self, **kwargs):
        return self.config.model_dump() | self.platform | kwargs


class DeadlineModel(LitellmModel):
    abort_exceptions = [*LitellmModel.abort_exceptions, TimeoutError]

    def __init__(self, deadline, **kwargs):
        super().__init__(**kwargs)
        self.deadline = deadline

    def _query(self, messages, **kwargs):
        # Recompute the request timeout for each of mini-swe's retry attempts.
        try:
            return super()._query(messages, **(kwargs | {"timeout": remaining(self.deadline)}))
        finally:
            remaining(self.deadline)


def run(instruction, sandbox, config, *, timeout=600, command_timeout=300, max_steps=64, max_format_errors=3, record):
    settings = get_config_from_spec(builtin_config_dir / "mini.yaml")
    # Omitted sampling fields inherit the training gateway's per-session defaults.
    settings["model"]["model_kwargs"].update(config.get("sampling_params", {}))
    settings["model"]["model_kwargs"].update(
        api_base=config["base_url"],
        api_key=config.get("api_key", "EMPTY"),
        num_retries=0,
    )
    settings["agent"].update(
        step_limit=max_steps,
        cost_limit=0,
        wall_time_limit_seconds=math.ceil(timeout),
        max_consecutive_format_errors=max_format_errors,
    )
    deadline = time.monotonic() + timeout
    environment = SandboxEnvironment(sandbox, deadline, **(settings["environment"] | {"timeout": command_timeout}))
    model = DeadlineModel(
        deadline,
        model_name=f"openai/{config['model_id']}",
        cost_tracking="ignore_errors",
        **settings["model"],
    )
    agent = DefaultAgent(model, environment, **settings["agent"])
    try:
        result = agent.run(instruction.strip())
        record["stop_reason"] = result["exit_status"]
        if result["exit_status"] == "TimeExceeded":
            raise TimeoutError("Agent time budget exhausted")
    except ContextWindowExceededError:
        record["stop_reason"] = "context_limit"
    finally:
        record["trajectory"] = agent.messages
