"""Deploy harness and task runtimes from a prepared manifest."""

# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "agentcore-rl-toolkit==0.2.0",
#     "boto3>=1.43.123",
# ]
# ///

import argparse
import json
import threading
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3

from agentcore_rl_toolkit.concurrency.rate_limiter import LocalRateLimiter


def write_json(path, value):
    """Replace ``path`` atomically, so an interrupted write never leaves a truncated manifest."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def find_runtime(client, name):
    """The ARN of the runtime named ``name``, or None."""
    kwargs = {}
    while True:
        page = client.list_agent_runtimes(**kwargs)
        for runtime in page.get("agentRuntimes", []):
            if runtime["agentRuntimeName"] == name:
                if runtime.get("status") == "DELETING":
                    raise RuntimeError(f"Runtime {name} is still being deleted; retry when it is gone")
                return runtime["agentRuntimeArn"]
        if not page.get("nextToken"):
            return None
        kwargs["nextToken"] = page["nextToken"]


def ensure_runtime(client, name, image, role, network, env, *, runtime_arn=None, max_lifetime=3600, serving_port=None):
    desired = {
        "agentRuntimeArtifact": {"containerConfiguration": {"containerUri": image}},
        "roleArn": role,
        "networkConfiguration": network,
        "protocolConfiguration": {"serverProtocol": "HTTP"},
        "environmentVariables": env,
        "lifecycleConfiguration": {"idleRuntimeSessionTimeout": 300, "maxLifetime": max_lifetime},
        "platformVersion": "V2",
    }
    if serving_port is not None:
        desired["protocolConfiguration"]["port"] = serving_port
    # A manifest without the ARN may still name a runtime deployed earlier.
    runtime_arn = runtime_arn or find_runtime(client, name)
    if runtime_arn:
        runtime_id = runtime_arn.rsplit("/", 1)[-1]
        current = client.get_agent_runtime(agentRuntimeId=runtime_id)
        # The service omits this field when no environment variables are set.
        current["environmentVariables"] = current.get("environmentVariables") or {}
        # Returned by get, but the service disallows writing it for new runtimes.
        current["networkConfiguration"].get("networkModeConfig", {}).pop("requireServiceS3Endpoint", None)
        if any(current.get(key) != value for key, value in desired.items()):
            client.update_agent_runtime(agentRuntimeId=runtime_id, **desired)
            print(f"Updating {name}", flush=True)
        else:
            print(f"Reusing {name}", flush=True)
    else:
        response = client.create_agent_runtime(agentRuntimeName=name, **desired)
        runtime_id = response["agentRuntimeId"]
        print(f"Creating {name}", flush=True)
    deadline = time.monotonic() + 1200
    while time.monotonic() < deadline:
        current = client.get_agent_runtime(agentRuntimeId=runtime_id)
        if current["status"] == "READY":
            endpoint = client.get_agent_runtime_endpoint(agentRuntimeId=runtime_id, endpointName="DEFAULT")
            if endpoint["status"] == "READY" and endpoint["liveVersion"] == current["agentRuntimeVersion"]:
                return current["agentRuntimeArn"]
        if current["status"].endswith("FAILED"):
            raise RuntimeError(current)
        time.sleep(10)
    raise TimeoutError(f"Runtime {name} did not become ready")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1, help="task runtimes deployed concurrently")
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text())
    manifest = json.loads(args.manifest.read_text())
    client = boto3.client("bedrock-agentcore-control", region_name=config["region"])
    limiter = LocalRateLimiter(tps_limit=1)
    limiter_lock = threading.Lock()

    def wait(**kwargs):
        with limiter_lock:
            limiter.wait_sync()

    # Gate every HTTP attempt, including SDK retries, across all deploy threads.
    client.meta.events.register("before-send.*.*", wait)
    harness_network = {
        "networkMode": "VPC",
        "networkModeConfig": {"subnets": config["subnets"], "securityGroups": config["harness_security_groups"]},
    }
    task_network = {
        "networkMode": "VPC",
        "networkModeConfig": {"subnets": config["subnets"], "securityGroups": config["task_security_groups"]},
    }
    max_lifetime = max(
        [3600, *(int(task["agent_timeout"] + task["verifier_timeout"]) + 300 for task in manifest["tasks"])]
    )
    manifest["harness_arn"] = ensure_runtime(
        client,
        config["name"] + "_harness",
        manifest["harness_image"],
        config["harness_role"],
        harness_network,
        {"VERIFIER_BUCKET": config["verifier_bucket"], "VERIFIER_REGION": config["verifier_region"]},
        runtime_arn=manifest.get("harness_arn"),
        max_lifetime=max_lifetime,
    )
    write_json(args.manifest, manifest)
    manifest_lock = threading.Lock()

    def deploy_task(task):
        arn = ensure_runtime(
            client,
            (config["name"] + "_" + task["task_id"]).replace("-", "_"),
            task["image_uri"],
            config["task_role"],
            task_network,
            {},
            runtime_arn=task.get("runtime_arn"),
            max_lifetime=max(3600, int(task["agent_timeout"] + task["verifier_timeout"]) + 300),
            serving_port=task.get("serving_port"),
        )
        with manifest_lock:
            task["runtime_arn"] = arn
            write_json(args.manifest, manifest)

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        # list() re-raises the first deploy failure after the others finish.
        list(pool.map(deploy_task, manifest["tasks"]))


if __name__ == "__main__":
    main()
