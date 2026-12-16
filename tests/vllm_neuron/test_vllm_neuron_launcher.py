"""serve.sh starts stock vllm serve with both refresh plugins and the selected profile."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SERVING = Path(__file__).resolve().parents[2] / "src/agentcore_rl_toolkit/backends/tinker_api/skyrl/serving/vllm_neuron"
CAPTURED_ENV = (
    "PYTHONPATH",
    "VLLM_API_KEY",
    "ART_BASE_CHECKPOINT",
    "ART_MERGED_CHECKPOINTS_DIR",
    "ART_TRAINER_CHECKPOINTS_URI",
    "NEURON_VISIBLE_DEVICES",
    "NEURON_PLATFORM_TARGET_OVERRIDE",
    "NEURON_LIBTORCH_CACHE_ROOT",
    "NEURON_RT_VISIBLE_CORES",
)


def launch(tmp_path, *args, **overrides):
    binary = tmp_path / "bin"
    binary.mkdir(exist_ok=True)
    capture = tmp_path / "vllm.json"
    fake = binary / "vllm"
    fake.write_text(
        f"#!{sys.executable}\nimport json, os, sys\n"
        f"json.dump({{'argv': sys.argv[1:], 'env': {{k: os.environ.get(k) for k in {CAPTURED_ENV!r}}}}}, "
        f"open({str(capture)!r}, 'w'))\n"
    )
    fake.chmod(0o755)
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("ART_", "NEURON_", "VLLM_NEURON_")) and key != "PYTHONPATH"
    }
    env.update(
        {
            "PATH": f"{binary}{os.pathsep}{os.environ['PATH']}",
            "HOME": str(tmp_path),
            "ART_BASE_CHECKPOINT": "/models/Qwen3.6-27B",
            "ART_MERGED_CHECKPOINTS_DIR": "/nvme/merged",
            "ART_TRAINER_CHECKPOINTS_URI": "s3://bucket/skyrl-checkpoints",
            "NEURON_RT_VISIBLE_CORES": "0-3",
        }
    )
    env.update(overrides)
    env = {key: value for key, value in env.items() if value is not None}
    result = subprocess.run(["bash", str(SERVING / "serve.sh"), *args], env=env, capture_output=True, text=True)
    return result, (json.loads(capture.read_text()) if result.returncode == 0 else None)


def test_launches_vllm_serve_with_both_plugins_and_profile(tmp_path):
    result, captured = launch(tmp_path, "--max-num-seqs", "4")
    assert result.returncode == 0, result.stderr
    argv, env = captured["argv"], captured["env"]
    assert argv[:2] == ["serve", "/models/Qwen3.6-27B"]
    assert argv[argv.index("--config") + 1] == str(SERVING / "config/trn2.48xlarge/qwen3.6-27b.yaml")
    assert argv[argv.index("--middleware") + 1] == "skyrl_sampler.ModelResolver"
    assert argv[argv.index("--worker-extension-cls") + 1] == "skyrl_sampler.WeightRefreshWorker"
    assert argv[argv.index("--api-server-count") + 1] == "1"
    assert argv[argv.index("--host") + 1] == "127.0.0.1"
    assert argv[argv.index("--served-model-name") + 1] == "initial"
    assert argv[-2:] == ["--max-num-seqs", "4"]
    # The serving folder, so skyrl_sampler (beside vllm_neuron/) is importable by name.
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(SERVING.parent)
    assert env["ART_BASE_CHECKPOINT"] == "/models/Qwen3.6-27B"
    assert env["ART_MERGED_CHECKPOINTS_DIR"] == "/nvme/merged"
    assert env["NEURON_PLATFORM_TARGET_OVERRIDE"] == "trn2" and env["NEURON_VISIBLE_DEVICES"] == "0-63"
    assert env["NEURON_LIBTORCH_CACHE_ROOT"] == str(tmp_path / ".cache/art-inference/trn2.48xlarge/qwen3.6-27b")
    assert env["NEURON_RT_VISIBLE_CORES"] is None


def test_environment_overrides_profile_defaults(tmp_path):
    result, captured = launch(
        tmp_path, "--data-parallel-size", "4", NEURON_VISIBLE_DEVICES="0-31", NEURON_LIBTORCH_CACHE_ROOT="/cache/27b"
    )
    assert result.returncode == 0, result.stderr
    assert captured["env"]["NEURON_VISIBLE_DEVICES"] == "0-31"
    assert captured["env"]["NEURON_LIBTORCH_CACHE_ROOT"] == "/cache/27b"


@pytest.mark.parametrize(
    "args,devices",
    [
        ((), "0-63"),  # The profile's TP8 x DP8.
        (("--data-parallel-size", "4"), "32-63"),  # Another block of cores, as when sharing an instance.
        (("--data-parallel-size=2",), "0-7,16-23"),
        (("-tp", "4", "--data-parallel-size", "4"), "0-15"),
        # The README's single-replica compile run.
        (("--data-parallel-size", "1", "--data-parallel-size-local", "1"), "0-7"),
        ((), "all"),  # Not a list of ranges and numbers: left to the Neuron runtime.
    ],
)
def test_visible_cores_matching_the_parallelism_start_vllm(tmp_path, args, devices):
    result, _ = launch(tmp_path, *args, NEURON_VISIBLE_DEVICES=devices)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "args,overrides",
    [
        ((), {"NEURON_VISIBLE_DEVICES": "0-31"}),  # TP8 x DP8 needs 64.
        (("--data-parallel-size", "2"), {"NEURON_VISIBLE_DEVICES": "0-63"}),
        # Fewer replicas per node than the profile, with the profile's devices.
        ((), {"ART_NUM_NODES": "2", "ART_HEAD_ADDRESS": "10.0.1.5", "ART_DATA_PARALLEL_SIZE_LOCAL": "4"}),
    ],
)
def test_visible_cores_that_do_not_match_the_parallelism_fail_before_starting_vllm(tmp_path, args, overrides):
    result, _ = launch(tmp_path, *args, VLLM_NEURON_BIND_HOST="10.0.1.5", VLLM_API_KEY="k", **overrides)
    assert result.returncode != 0 and "NEURON_VISIBLE_DEVICES" in result.stderr
    assert not (tmp_path / "vllm.json").exists()


def test_fewer_replicas_per_node_start_with_matching_cores(tmp_path):
    result, captured = launch(
        tmp_path,
        ART_NUM_NODES="2",
        ART_HEAD_ADDRESS="10.0.1.5",
        ART_DATA_PARALLEL_SIZE_LOCAL="4",
        NEURON_VISIBLE_DEVICES="0-31",
        VLLM_NEURON_BIND_HOST="10.0.1.5",
        VLLM_API_KEY="k",
    )
    assert result.returncode == 0, result.stderr
    assert option(captured["argv"], "--data-parallel-size") == "8"


@pytest.mark.parametrize(
    "missing", ["ART_BASE_CHECKPOINT", "ART_MERGED_CHECKPOINTS_DIR", "ART_TRAINER_CHECKPOINTS_URI"]
)
def test_required_settings_fail_before_starting_vllm(tmp_path, missing):
    result, _ = launch(tmp_path, **{missing: None})
    assert result.returncode != 0 and missing in result.stderr
    assert not (tmp_path / "vllm.json").exists()


def test_unknown_profile_fails_before_starting_vllm(tmp_path):
    result, _ = launch(tmp_path, ART_SERVING_PROFILE="qwen3.5-4b")
    assert result.returncode != 0 and "No serving profile" in result.stderr
    assert not (tmp_path / "vllm.json").exists()


def test_private_bind_requires_an_api_key(tmp_path):
    result, _ = launch(tmp_path, VLLM_NEURON_BIND_HOST="10.0.1.5")
    assert result.returncode != 0 and "VLLM_API_KEY" in result.stderr
    assert not (tmp_path / "vllm.json").exists()
    result, captured = launch(tmp_path, VLLM_NEURON_BIND_HOST="10.0.1.5", VLLM_API_KEY="secret")
    assert result.returncode == 0, result.stderr
    argv = captured["argv"]
    assert argv[argv.index("--host") + 1] == "10.0.1.5"
    # vLLM reads the key from the environment; it is not placed on the command line.
    assert captured["env"]["VLLM_API_KEY"] == "secret" and "secret" not in argv


def option(argv, name):
    return argv[argv.index(name) + 1] if name in argv else None


def test_head_node_serves_the_api_for_replicas_on_every_node(tmp_path):
    result, captured = launch(
        tmp_path, ART_NUM_NODES="2", ART_HEAD_ADDRESS="10.0.1.5", VLLM_NEURON_BIND_HOST="10.0.1.5", VLLM_API_KEY="k"
    )
    assert result.returncode == 0, result.stderr
    argv = captured["argv"]
    # The profile's eight replicas per node; vLLM's internal load balancing spans both nodes.
    assert option(argv, "--data-parallel-size") == "16" and option(argv, "--data-parallel-size-local") == "8"
    assert option(argv, "--data-parallel-address") == "10.0.1.5"
    assert option(argv, "--data-parallel-rpc-port") == "13345"
    assert option(argv, "--api-server-count") == "1" and option(argv, "--host") == "10.0.1.5"
    assert "--headless" not in argv and "--data-parallel-start-rank" not in argv
    assert option(argv, "--worker-extension-cls") == "skyrl_sampler.WeightRefreshWorker"


def test_other_nodes_run_headless_replicas_with_their_own_refresh_settings(tmp_path):
    result, captured = launch(
        tmp_path,
        ART_NUM_NODES="3",
        ART_NODE_RANK="2",
        ART_HEAD_ADDRESS="10.0.1.5",
        ART_DATA_PARALLEL_RPC_PORT="14000",
        ART_MERGED_CHECKPOINTS_DIR="/nvme/node-2",
    )
    assert result.returncode == 0, result.stderr  # Headless nodes bind no API, so need no API key.
    argv, env = captured["argv"], captured["env"]
    assert "--headless" in argv and option(argv, "--data-parallel-start-rank") == "16"
    assert option(argv, "--data-parallel-size") == "24" and option(argv, "--data-parallel-rpc-port") == "14000"
    # vLLM rejects --api-server-count with --headless.
    assert "--api-server-count" not in argv and "--host" not in argv
    assert option(argv, "--worker-extension-cls") == "skyrl_sampler.WeightRefreshWorker"
    assert env["ART_MERGED_CHECKPOINTS_DIR"] == "/nvme/node-2"


def test_single_node_launch_has_no_data_parallel_coordination_flags(tmp_path):
    result, captured = launch(tmp_path)
    assert result.returncode == 0, result.stderr
    assert not [a for a in captured["argv"] if a.startswith("--data-parallel") or a == "--headless"]


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"ART_NUM_NODES": "2"}, "ART_HEAD_ADDRESS"),
        ({"ART_NUM_NODES": "2", "ART_HEAD_ADDRESS": "0.0.0.0"}, "private IP"),
        ({"ART_NUM_NODES": "2", "ART_HEAD_ADDRESS": "127.0.0.1"}, "private IP"),
        ({"ART_NUM_NODES": "2", "ART_NODE_RANK": "2", "ART_HEAD_ADDRESS": "10.0.1.5"}, "ART_NODE_RANK"),
        ({"ART_NUM_NODES": "0"}, "ART_NODE_RANK"),
        ({"ART_NUM_NODES": "2", "ART_HEAD_ADDRESS": "10.0.1.5", "ART_DATA_PARALLEL_SIZE_LOCAL": "x"}, "LOCAL"),
    ],
)
def test_invalid_multi_node_settings_fail_before_starting_vllm(tmp_path, overrides, message):
    result, _ = launch(tmp_path, **overrides)
    assert result.returncode != 0 and message in result.stderr
    assert not (tmp_path / "vllm.json").exists()
