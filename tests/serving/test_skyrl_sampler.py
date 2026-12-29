"""Checkpoint integrity and all-replica acknowledgements are activation invariants."""

import asyncio
import gc
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import types
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

SERVING = Path(__file__).resolve().parents[2] / "src/agentcore_rl_toolkit/backends/tinker_api/skyrl/serving"
# As serve.sh does, the serving folder provides the skyrl_sampler package by name.
sys.path.insert(0, str(SERVING))
# The package re-exports the plugins; tests patch names in the modules that define and use them.
from skyrl_sampler import config as rconfig  # noqa: E402
from skyrl_sampler import merge as rmerge  # noqa: E402
from skyrl_sampler import middleware as rmiddleware  # noqa: E402
from skyrl_sampler import neuron as rneuron  # noqa: E402
from skyrl_sampler import prepare as rprepare  # noqa: E402
from skyrl_sampler import worker as rworker  # noqa: E402


@pytest.mark.parametrize("field", ["vision_neuron_config", "encoder_neuron_config"])
def test_encoder_cache_reset_rejects_encoder_in_either_runner_layout(field):
    worker = rworker.WeightRefreshWorker()
    worker.model_runner = SimpleNamespace(**{field: None})
    worker.supply_encoder_cache_reset()
    worker.reset_encoder_cache()
    setattr(worker.model_runner, field, object())
    with pytest.raises(ValueError, match="vision encoder"):
        worker.reset_encoder_cache()


PACKAGE_NAME = "agentcore_rl_toolkit.backends.tinker_api.skyrl.serving.skyrl_sampler"


@pytest.mark.parametrize("name", ["skyrl_sampler", PACKAGE_NAME])
def test_vllm_imports_plugins_by_name_without_starting_anything(name):
    """vLLM imports --middleware in the API server and --worker-extension-cls in each worker."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import importlib, sys; "
            "module = importlib.import_module(sys.argv[1]); "
            "assert callable(module.ModelResolver) and callable(module.WeightRefreshWorker)",
            name,
        ],
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(SERVING), str(Path(__file__).resolve().parents[2] / "src"), *sys.path]),
        },
        check=True,
        capture_output=True,
        text=True,
    )


def test_load_settings_fails_startup_when_incomplete_or_invalid(monkeypatch, tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    env = {
        "ART_MERGED_CHECKPOINTS_DIR": str(tmp_path),
        "ART_BASE_CHECKPOINT": str(base),
        "ART_TRAINER_CHECKPOINTS_URI": "s3://bucket/skyrl-checkpoints",
    }
    settings = rconfig.load_settings(env)
    assert (settings.merged_dir, settings.base_checkpoint) == (str(tmp_path.resolve()), str(base.resolve()))
    with pytest.raises(ValueError, match="ART_TRAINER_CHECKPOINTS_URI"):
        rconfig.load_settings({**env, "ART_TRAINER_CHECKPOINTS_URI": ""})
    with pytest.raises(ValueError, match="s3://"):
        rconfig.load_settings({**env, "ART_TRAINER_CHECKPOINTS_URI": "/local/path"})
    with pytest.raises(FileNotFoundError):
        rconfig.load_settings({**env, "ART_MERGED_CHECKPOINTS_DIR": str(tmp_path / "missing")})
    # vLLM's build_app constructs the middleware from the environment, so vllm serve stops here.
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("ART_TRAINER_CHECKPOINTS_URI", "/local/path")
    with pytest.raises(ValueError, match="s3://"):
        rmiddleware.ModelResolver(app=None)


@pytest.mark.parametrize(
    "uri,location",
    [
        # As cloudpathlib.S3Path(uri) / "model_ab" / ... names them on the trainer.
        ("s3://bucket/skyrl-checkpoints", ("bucket", "skyrl-checkpoints")),
        ("s3://bucket/a/b/", ("bucket", "a/b")),
        ("s3://bucket", ("bucket", "")),
        ("s3://bucket//p", ("bucket", "p")),
        ("s3://bucket/p?x#y", ("bucket", "p?x#y")),
    ],
)
def test_s3_location_splits_the_checkpoints_base_as_skyrl_does(uri, location):
    assert rconfig.s3_location(uri) == location


@pytest.mark.parametrize("uri", ["/local/path", "s3://", "s3:///prefix", "https://bucket/prefix"])
def test_s3_location_requires_an_s3_bucket(uri):
    with pytest.raises(ValueError, match="s3://bucket"):
        rconfig.s3_location(uri)


def test_controller_requires_loopback_or_api_key_and_the_worker_extension(monkeypatch, tmp_path):
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    settings = SimpleNamespace(merged_dir=str(tmp_path), base_checkpoint="/base", trainer_checkpoints_uri="s3://b/p")

    def app(**args):
        defaults = {"host": "127.0.0.1", "worker_extension_cls": "skyrl_sampler.WeightRefreshWorker"}
        return SimpleNamespace(state=SimpleNamespace(args=SimpleNamespace(**{**defaults, **args})))

    assert rmiddleware.RefreshController(app(), settings).merged_dir == str(tmp_path)
    with pytest.raises(ValueError, match="--host"):
        rmiddleware.RefreshController(app(host=None), settings)
    with pytest.raises(ValueError, match="--api-key or VLLM_API_KEY"):
        rmiddleware.RefreshController(app(host="10.0.1.5"), settings)
    # A private address is allowed once vLLM requires an API key.
    assert rmiddleware.RefreshController(app(host="10.0.1.5", api_key=["secret"]), settings).tokens == ["secret"]
    with pytest.raises(ValueError, match="worker-extension-cls"):
        rmiddleware.RefreshController(app(worker_extension_cls=""), settings)
    with pytest.raises(ValueError, match="--api-server-count 1"):
        rmiddleware.RefreshController(app(api_server_count=8), settings)
    assert rmiddleware.RefreshController(app(api_server_count=1), settings).merged_dir == str(tmp_path)


def checkpoint(root, name):
    path = root / name
    path.mkdir()
    (path / "model.safetensors").write_bytes(name.encode())
    return path


def test_collective_checks_every_replica_and_propagates_remote_failure():
    class Core:
        core_engines = [0, 1, 2]
        fail = False

        async def _call_utility_async(self, *args, engine):
            if engine == 2 and self.fail:
                raise RuntimeError("replica 2 failed")
            return [{"pid": engine * 4 + rank} for rank in range(4)]

    class Engine:
        engine_core = Core()

    engine = Engine()
    results = asyncio.run(rmiddleware.all_workers(engine, "apply_checkpoint", "new"))
    assert len({r["pid"] for r in results}) == 12
    engine.engine_core.fail = True
    with pytest.raises(RuntimeError, match="replica 2"):
        asyncio.run(rmiddleware.all_workers(engine, "apply_checkpoint", "new"))


def serving_app(monkeypatch, workers=None):
    """FastAPI stand-in for vLLM's app: /v1/completions echoes the served model."""
    fastapi = pytest.importorskip("fastapi")
    protocol = types.ModuleType("vllm.entrypoints.openai.models.protocol")
    protocol.BaseModelPath = SimpleNamespace
    monkeypatch.setitem(sys.modules, protocol.__name__, protocol)
    calls = []

    class Engine:
        vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=4))
        engine_core = SimpleNamespace(core_engines=[0, 1, 2])

        async def pause_generation(self, **kwargs):
            calls.append(("pause", kwargs))

        async def resume_generation(self):
            calls.append(("resume", {}))

    async def all_ok(engine, method, *args):
        calls.append((method, args))
        return [{"host": "head", "pid": i, "version": args[-1]} for i in range(12)]

    monkeypatch.setattr(rmiddleware, "all_workers", workers or all_ok)
    app = fastapi.FastAPI()
    models = SimpleNamespace(base_model_paths=[SimpleNamespace(name="base", model_path="/base")])
    gate = {"entered": asyncio.Event(), "finish": asyncio.Event(), "slow": False}

    def init_state():
        # vLLM populates these in init_app_state, after build_app returns.
        app.state.engine_client = Engine()
        app.state.openai_serving_models = models

    app.init_state = init_state

    @app.get("/health")
    async def health():
        return {"ok": True}

    @app.post("/v1/completions")
    async def completions(body: dict, request: fastapi.Request):
        if gate["slow"]:
            gate["entered"].set()
            await gate["finish"].wait()
        return {
            "model": models.base_model_paths[0].name,
            "requested": body["model"],
            "logprobs": body.get("logprobs"),
            "rank": request.headers.get("x-data-parallel-rank"),
        }

    return app, models, calls, gate


def on_nodes(prepare, hosts=("node-0",)):
    """Stand-in for ``prepare_on_nodes``: runs ``prepare(version)`` once per refresh, off the event loop."""

    async def fake(engine, version, expected):
        await asyncio.to_thread(prepare, version)
        return [
            {"host": hosts[i % len(hosts)], "pid": i, "version": version, "state": "ready"} for i in range(expected)
        ]

    return fake


def install_routes(app, root, base_path, checkpoints_prefix, sampled_logprobs_only=False):
    """Attach the middleware as vLLM's build_app does for ``--middleware``, with explicit settings."""
    settings = SimpleNamespace(
        merged_dir=root,
        base_checkpoint=base_path,
        trainer_checkpoints_uri=checkpoints_prefix,
        sampled_logprobs_only=sampled_logprobs_only,
    )
    app.add_middleware(rmiddleware.ModelResolver, settings=settings)


def sample(client, model):
    return client.post("/v1/completions", json={"model": model, "prompt": [1, 2]})


@pytest.mark.parametrize("fail_apply", [False, True])
def test_new_model_name_triggers_one_refresh_and_waits_instead_of_failing(monkeypatch, tmp_path, fail_apply):
    httpx = pytest.importorskip("httpx")
    entered, proceed = asyncio.Event(), asyncio.Event()
    prepared = []

    def prepare(version):
        prepared.append(version)

    monkeypatch.setattr(rmiddleware, "prepare_on_nodes", on_nodes(prepare))

    async def workers(engine, method, *args):
        calls.append((method, args))
        if method == "stage_checkpoint":
            entered.set()
            await proceed.wait()
        if method == "apply_checkpoint" and fail_apply:
            raise RuntimeError("one replica failed after partial copy")
        return [{"host": "head", "pid": i, "version": args[-1]} for i in range(12)]

    app, models, calls, gate = serving_app(monkeypatch, workers)
    install_routes(app, str(tmp_path), "/base", "s3://bucket/skyrl-checkpoints")
    app.init_state()

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            gate["slow"] = True
            old_request = asyncio.create_task(sample(client, "base"))
            await gate["entered"].wait()
            gate["slow"] = False
            first = asyncio.create_task(sample(client, "model_ab12cd34_step-1"))
            second = asyncio.create_task(sample(client, "model_ab12cd34_step-1"))
            for _ in range(200):
                if (await client.get("/health")).status_code == 503:
                    break
                await asyncio.sleep(0.001)
            else:
                pytest.fail("Refresh did not block admission")
            assert not any(name == "pause" for name, _ in calls), "Weights changed under an in-flight request"
            gate["finish"].set()
            assert (await old_request).json()["model"] == "base"
            await asyncio.wait_for(entered.wait(), 5)
            assert models.base_model_paths[0].name == "base"
            proceed.set()
            results = await asyncio.gather(first, second)
            assert prepared == ["model_ab12cd34_step-1"]
            if fail_apply:
                assert [r.status_code for r in results] == [500, 500]
                assert results[0].json()["restart_required"] is True
                assert not any(name == "resume" for name, _ in calls)
                assert (await client.get("/health")).status_code == 503
                assert (await sample(client, "base")).status_code == 503
            else:
                assert [r.json()["model"] for r in results] == ["model_ab12cd34_step-1"] * 2
                assert calls[0] == ("pause", {"mode": "wait", "clear_cache": True})
                assert [name for name, _ in calls[1:]] == [
                    "stage_checkpoint",
                    "apply_checkpoint",
                    "resume",
                    "release_checkpoint",
                ]
                # Workers resolve their own node's copy; only the version crosses nodes.
                assert calls[1] == ("stage_checkpoint", ("model_ab12cd34_step-1",))
                assert calls[-1] == ("release_checkpoint", ("base",))
                stale = await sample(client, "base")
                assert stale.status_code == 409 and "replaced" in stale.json()["error"]

    asyncio.run(scenario())


def test_failed_preparation_keeps_old_version_and_allows_retry(monkeypatch, tmp_path):
    httpx = pytest.importorskip("httpx")
    entered, release = threading.Event(), threading.Event()
    attempts = []

    def prepare(version):
        attempts.append(version)
        if len(attempts) == 1:
            entered.set()
            assert release.wait(5)
            raise RuntimeError("Preparation failed on node-1: ValueError: corrupt adapter")

    monkeypatch.setattr(rmiddleware, "prepare_on_nodes", on_nodes(prepare))
    app, models, calls, _ = serving_app(monkeypatch)
    install_routes(app, str(tmp_path), "/base", "s3://bucket/skyrl-checkpoints")
    app.init_state()

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            pending = asyncio.create_task(sample(client, "model_ab12cd34_step-1"))
            assert await asyncio.to_thread(entered.wait, 5)
            try:
                # The old version keeps serving while the new one downloads and merges.
                assert (await sample(client, "base")).json()["model"] == "base"
                assert (await client.get("/health")).status_code == 200
            finally:
                release.set()
            response = await pending
            assert response.status_code == 500 and response.json()["restart_required"] is False
            assert models.base_model_paths[0].name == "base" and not calls
            retry = await sample(client, "model_ab12cd34_step-1")
            assert retry.json()["model"] == "model_ab12cd34_step-1"

    asyncio.run(scenario())


def test_a_drain_timeout_pauses_with_abort_and_completes_the_refresh(monkeypatch, tmp_path):
    httpx = pytest.importorskip("httpx")
    monkeypatch.setattr(rmiddleware, "DRAIN_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(rmiddleware, "prepare_on_nodes", on_nodes(lambda version: None))
    app, models, calls, gate = serving_app(monkeypatch)
    install_routes(app, str(tmp_path), "/base", "s3://bucket/skyrl-checkpoints")
    app.init_state()

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            gate["slow"] = True
            straggler = asyncio.create_task(sample(client, "base"))
            await gate["entered"].wait()
            gate["slow"] = False
            try:
                # The straggler never finishes on its own; the refresh must not wait for it, or fail.
                response = await asyncio.wait_for(sample(client, "model_ab12cd34_step-1"), 5)
                assert response.status_code == 200 and response.json()["model"] == "model_ab12cd34_step-1"
                assert calls[0] == ("pause", {"mode": "abort", "clear_cache": True})
                assert (await client.get("/health")).status_code == 200
            finally:
                gate["finish"].set()
            await straggler

    asyncio.run(scenario())


def test_a_staging_failure_resumes_the_old_version_without_a_restart(monkeypatch, tmp_path):
    httpx = pytest.importorskip("httpx")
    monkeypatch.setattr(rmiddleware, "prepare_on_nodes", on_nodes(lambda version: None))

    async def workers(engine, method, *args):
        calls.append((method, args))
        if method == "stage_checkpoint":
            raise RuntimeError("one worker could not read its shard")
        return [{"host": "head", "pid": i, "version": args[-1]} for i in range(12)]

    app, models, calls, _ = serving_app(monkeypatch, workers)
    install_routes(app, str(tmp_path), "/base", "s3://bucket/skyrl-checkpoints")
    app.init_state()

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            response = await sample(client, "model_ab12cd34_step-1")
            assert response.status_code == 500 and response.json()["restart_required"] is False
            # Staging only read to CPU, so the paused engine resumes on the unchanged old weights.
            assert [name for name, _ in calls] == ["pause", "stage_checkpoint", "resume"]
            assert models.base_model_paths[0].name == "base"
            assert (await sample(client, "base")).json()["model"] == "base"
            assert (await client.get("/health")).status_code == 200

    asyncio.run(scenario())


class FakeChild:
    """``subprocess.Popen`` stand-in: runs the ``prepare`` child in-process with the node's settings."""

    started = []
    modes = []

    def __init__(self, argv, settings):
        assert argv[1:3] == ["-m", "skyrl_sampler.prepare"]
        version, status, mode = argv[3], argv[4], (argv[5] if len(argv) > 5 else None)
        FakeChild.started.append((settings.merged_dir, version))
        FakeChild.modes.append(mode)
        environ = {
            "ART_MERGED_CHECKPOINTS_DIR": settings.merged_dir,
            "ART_BASE_CHECKPOINT": settings.base_checkpoint,
            "ART_TRAINER_CHECKPOINTS_URI": "s3://bucket/skyrl-checkpoints",
        }
        self.code = 0 if rprepare.prepare_node(version, status, environ, mode)["state"] == "ready" else 1

    def poll(self):
        return self.code


def node(tmp_path, name):
    """One sampler node: its own refresh root and immutable base, as on separate hosts."""
    root, base = tmp_path / name / "merged", tmp_path / name / "base"
    root.mkdir(parents=True)
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    return SimpleNamespace(
        merged_dir=str(root.resolve()), base_checkpoint=str(base.resolve()), prepare_threads=2, name=name
    )


def node_workers(monkeypatch, nodes, per_node):
    """Real WeightRefreshWorker preparation and release on simulated nodes; staging is faked.

    PIDs repeat across nodes, as they may on separate hosts, but not within a node. Each node runs
    TP2 engines, numbered per node as vLLM numbers them.
    """
    workers = []
    for settings in nodes:
        for rank in range(per_node):
            worker = rworker.WeightRefreshWorker()
            worker.rank, worker._art_settings = rank, settings
            worker.local_rank = rank % 2
            worker.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_rank_local=rank // 2))
            worker.resident_model = lambda: None  # Checked in its own tests; staging is faked here.
            worker.acknowledgement = lambda version, settings=settings, rank=rank, **fields: {
                "host": settings.name,
                "pid": 1000 + rank,
                "version": version,
                **fields,
            }
            workers.append(worker)

    def popen(argv, *args, **kwargs):
        root = str(Path(argv[4]).parents[2])  # <merged_dir>/.refresh/<version>/<attempt>.json
        return FakeChild(argv, next(n for n in nodes if n.merged_dir == root))

    monkeypatch.setattr(rprepare.subprocess, "Popen", popen)

    async def dispatch(engine, method, *args):
        if method in ("prepare_checkpoint", "release_checkpoint"):
            return [getattr(worker, method)(*args) for worker in workers]
        return [worker.acknowledgement(args[0]) for worker in workers]

    dispatch.workers = workers
    return dispatch


def merged_checkpoints(monkeypatch):
    """Stand-in for the S3 download and CPU merge: writes a weights-only checkpoint."""

    def prepare(version, *, base_checkpoint, merged_dir, **kwargs):
        target = Path(merged_dir) / version
        if target.exists():
            shutil.rmtree(target)  # As prepare_adapter does when a full merge replaces a delta.
        target.mkdir()
        (target / "model.safetensors").write_bytes(version.encode())
        return target

    monkeypatch.setattr(rprepare, "prepare_adapter", prepare)


def test_every_node_merges_its_own_copy_once_and_releases_only_the_replaced_one(monkeypatch, tmp_path):
    httpx = pytest.importorskip("httpx")
    FakeChild.started = []
    merged_checkpoints(monkeypatch)
    nodes = [node(tmp_path, "head"), node(tmp_path, "node-1")]
    workers = node_workers(monkeypatch, nodes, per_node=4)
    app, models, _, _ = serving_app(monkeypatch, workers)
    install_routes(app, nodes[0].merged_dir, nodes[0].base_checkpoint, "s3://bucket/skyrl-checkpoints")
    app.init_state()
    # Two replicas of TP4, one per node: eight acknowledgements per step.
    app.state.engine_client.engine_core.core_engines = [0, 1]
    models.base_model_paths[0].model_path = nodes[0].base_checkpoint

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            first = await sample(client, "model_ab12cd34_step-1")
            assert first.status_code == 200, first.json()
            assert first.json()["model"] == "model_ab12cd34_step-1"
            # One preparation per node, by its leader, although four workers per node polled.
            assert [w.leads_node() for w in workers.workers] == [True, False, False, False] * len(nodes)
            assert sorted(FakeChild.started) == sorted((n.merged_dir, "model_ab12cd34_step-1") for n in nodes)
            assert models.base_model_paths[0].model_path == str(Path(nodes[0].merged_dir) / "model_ab12cd34_step-1")
            assert (await sample(client, "model_ab12cd34_step-2")).status_code == 200
            for settings in nodes:
                root = Path(settings.merged_dir)
                assert not (root / "model_ab12cd34_step-1").exists()
                assert (root / "model_ab12cd34_step-2").is_dir() and Path(settings.base_checkpoint).is_dir()
                # Only the served version's preparation results remain.
                assert [p.name for p in (root / rprepare.STATUS_DIR).iterdir()] == ["model_ab12cd34_step-2"]
                assert len(list((root / rprepare.STATUS_DIR / "model_ab12cd34_step-2").iterdir())) == 1

    asyncio.run(scenario())


class FakeS3:
    def __init__(self, objects, missing_code="404"):
        self.objects, self.gets, self.missing_code = objects, [], missing_code

    def head_object(self, Bucket, Key):
        from botocore.exceptions import ClientError

        if (Bucket, Key) not in self.objects:
            # Without s3:ListBucket, S3 reports a missing key as 403.
            raise ClientError({"Error": {"Code": self.missing_code}}, "HeadObject")
        return {}

    def get_object(self, Bucket, Key):
        self.gets.append(Key)
        data = self.objects[(Bucket, Key)]
        return {"ContentLength": len(data), "Body": io.BytesIO(data)}


def sampler_archive(files):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz", compresslevel=0) as tar:
        for name, data in files.items():
            info = tarfile.TarInfo("./" + name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def test_a_checkpoints_base_without_prefix_finds_the_archive_at_the_bucket_root():
    pytest.importorskip("botocore")
    client = FakeS3({("bucket", "model_ab12cd34/sampler_weights/step-2.tar.gz"): b"x"}, "404")
    assert rprepare.sampler_checkpoint_key("model_ab12cd34_step-2", "s3://bucket", client) == (
        "bucket",
        "model_ab12cd34/sampler_weights/step-2.tar.gz",
    )


@pytest.mark.parametrize("missing_code", ["404", "403"])
def test_model_name_resolves_to_exactly_one_skyrl_sampler_archive(missing_code):
    pytest.importorskip("botocore")
    key = "skyrl/model_ab12cd34/sampler_weights/run_1-step-2.tar.gz"
    client = FakeS3({("bucket", key): b"x"}, missing_code)
    assert rprepare.sampler_checkpoint_key("model_ab12cd34_run_1-step-2", "s3://bucket/skyrl", client) == (
        "bucket",
        key,
    )
    with pytest.raises(LookupError):
        rprepare.sampler_checkpoint_key("model_ab12cd34_missing", "s3://bucket/skyrl", client)
    ambiguous = FakeS3(
        {
            ("bucket", "skyrl/a/sampler_weights/b_c.tar.gz"): b"x",
            ("bucket", "skyrl/a_b/sampler_weights/c.tar.gz"): b"x",
        }
    )
    with pytest.raises(LookupError, match="ambiguous"):
        rprepare.sampler_checkpoint_key("a_b_c", "s3://bucket/skyrl", ambiguous)


def test_prepare_adapter_extracts_skyrl_archive_and_reuses_completed_merge(monkeypatch, tmp_path):
    pytest.importorskip("botocore")
    adapter = {
        "adapter_config.json": b'{"peft_type": "LORA"}',
        "adapter_model.safetensors": b"weights",
        "tokenizer.json": b"{}",
    }
    key = "skyrl/model_ab12cd34/sampler_weights/step-1.tar.gz"
    client = FakeS3({("bucket", key): sampler_archive(adapter)})
    merged = []

    def merge(base_path, adapter_path, output_path, mode="full"):
        merged.append({p.name: p.read_bytes() for p in Path(adapter_path).iterdir()})
        output_path.mkdir()
        return output_path

    monkeypatch.setattr(rprepare, "merge_adapter", merge)
    options = dict(
        base_checkpoint="/base", merged_dir=tmp_path, trainer_checkpoints_uri="s3://bucket/skyrl", client=client
    )
    assert rprepare.prepare_adapter("model_ab12cd34_step-1", **options) == tmp_path / "model_ab12cd34_step-1"
    assert merged == [adapter]
    assert rprepare.prepare_adapter("model_ab12cd34_step-1", **options) == tmp_path / "model_ab12cd34_step-1"
    assert len(merged) == 1 and client.gets == [key]
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".adapter-")]


@pytest.mark.parametrize("model", ["../escape", "model ab", "model_ab/step-1"])
def test_a_name_that_is_not_a_skyrl_model_name_is_404_without_a_refresh(monkeypatch, tmp_path, model):
    httpx = pytest.importorskip("httpx")
    methods = []

    async def workers(engine, method, *args):
        methods.append(method)
        raise AssertionError("no worker is asked to prepare")

    nodes = [node(tmp_path, "head")]
    app, models, calls, _ = serving_app(monkeypatch, workers)
    install_routes(app, nodes[0].merged_dir, nodes[0].base_checkpoint, "s3://bucket/skyrl-checkpoints")
    app.init_state()

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            response = await sample(client, model)
            assert response.status_code == 404 and "not a SkyRL" in response.json()["error"]
            assert (await sample(client, "base")).json()["model"] == "base"

    asyncio.run(scenario())
    assert methods == [] and calls == []


@pytest.mark.parametrize(
    "name,expected",
    [
        ("model_ab12cd34_step-1", True),
        ("step-1", True),
        ("../escape", False),
        # re.match would accept "a/b", "model ab" and "x\n": every character must qualify.
        ("a/b", False),
        (".", False),
        ("model ab", False),
        ("x\n", False),
        ("", False),
        (None, False),
        (7, False),
    ],
)
def test_is_model_name_requires_every_character_to_be_safe(name, expected):
    assert rconfig.is_model_name(name) is expected


def test_version_directories_accept_only_skyrl_model_names(tmp_path):
    assert rprepare.version_dir(tmp_path, "model_ab12cd34_step-1") == tmp_path / "model_ab12cd34_step-1"
    for name in ("../escape", "a/b", "", ".", None):
        with pytest.raises(LookupError, match="not a SkyRL"):
            rprepare.version_dir(tmp_path, name)
    status = rprepare.node_status(tmp_path, "../escape", "a" * 32)
    assert status["state"] == "failed" and status["not_found"] is True and not any(tmp_path.iterdir())


def test_unknown_model_name_is_404_and_leaves_serving_unchanged(monkeypatch, tmp_path):
    httpx = pytest.importorskip("httpx")

    def prepare(version, **kwargs):
        raise LookupError(f"No unique readable SkyRL sampler checkpoint for model {version!r}")

    monkeypatch.setattr(rprepare, "prepare_adapter", prepare)
    nodes = [node(tmp_path, "head"), node(tmp_path, "node-1")]
    app, models, calls, _ = serving_app(monkeypatch, node_workers(monkeypatch, nodes, per_node=6))
    install_routes(app, nodes[0].merged_dir, nodes[0].base_checkpoint, "s3://bucket/skyrl-checkpoints")
    app.init_state()
    app.state.engine_client.engine_core.core_engines = [0, 1, 2]  # TP4 x 3 = 12 workers.

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            response = await sample(client, "model_ab12cd34_missing")
            assert response.status_code == 404 and response.json()["restart_required"] is False
            assert (await sample(client, "base")).json()["model"] == "base" and not calls

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "sampled_only,requested,forwarded",
    [
        (True, True, 0),
        (True, 1, 0),
        (True, 5, 400),
        (True, 0, 0),
        (True, None, None),
        # Profiles that return top logprobs forward the request unchanged.
        (False, True, True),
        (False, 5, 5),
    ],
)
def test_completion_logprobs_follow_the_profiles_sampler(monkeypatch, tmp_path, sampled_only, requested, forwarded):
    httpx = pytest.importorskip("httpx")
    app, _, _, _ = serving_app(monkeypatch)
    install_routes(app, str(tmp_path), "/base", "s3://bucket/skyrl-checkpoints", sampled_logprobs_only=sampled_only)
    app.init_state()

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            body = {"model": "base", "prompt": [1, 2]}
            if requested is not None:
                body["logprobs"] = requested
            response = await client.post("/v1/completions", json=body)
            if forwarded == 400:
                assert response.status_code == 400 and response.json()["error"] == "Invalid request"
                return
            assert response.status_code == 200
            assert response.json()["logprobs"] == forwarded

    asyncio.run(scenario())


def test_worker_rejects_a_resident_model_without_load_weights(tmp_path):
    pytest.importorskip("torch")
    worker = rworker.WeightRefreshWorker()
    worker.model_runner = SimpleNamespace(model=object(), drafter=None, vision_neuron_config=None)
    # Workers resolve the checkpoint in their own node's refresh root.
    worker._art_settings = SimpleNamespace(merged_dir=str(tmp_path.parent))
    with pytest.raises(ValueError, match="model with load_weights"):
        worker.stage_checkpoint(tmp_path.name)
    with pytest.raises(LookupError, match="SkyRL"):
        worker.stage_checkpoint("../escape")


def test_release_host_memory_frees_what_reference_cycles_hold():
    class Shard:
        pass

    gc.disable()  # Only release_host_memory may collect here.
    try:
        shard = Shard()
        held = weakref.ref(shard)
        type("Loader", (), {"shard": shard})  # A class is always in a reference cycle, like neuron's loader classes.
        del shard
        assert held() is not None
        rworker.release_host_memory()
        assert held() is None
    finally:
        gc.enable()


def test_a_refresh_releases_host_memory_before_and_after_staging_and_after_applying(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    released = []
    monkeypatch.setattr(rworker, "release_host_memory", lambda trim=True: released.append(trim))
    resident, shard = torch.nn.Linear(2, 2, bias=False), {"weight": torch.ones(2, 2)}
    (tmp_path / "model_ab_step-1").mkdir()
    worker = rworker.WeightRefreshWorker()
    worker.rank, worker._art_settings = 0, SimpleNamespace(merged_dir=str(tmp_path))
    worker.resident_model = lambda: resident
    worker.loader = SimpleNamespace(empty_copy=lambda model: None, load_full=lambda staged, checkpoint: shard)
    assert worker.stage_checkpoint("model_ab_step-1")["mode"] == "full"
    assert released == [True, False]  # Collect and trim before staging; collect after it.
    assert worker.apply_checkpoint("model_ab_step-1")["parameters"] == 1
    assert released == [True, False, True] and worker._art_staged is None
    assert torch.equal(resident.weight, shard["weight"])


def test_api_key_is_checked_before_a_new_model_name_starts_a_refresh(monkeypatch, tmp_path):
    httpx = pytest.importorskip("httpx")
    monkeypatch.setenv("VLLM_API_KEY", "secret")
    prepared = []

    def prepare(version, **kwargs):
        prepared.append(version)
        path = tmp_path / version
        path.mkdir()
        return str(path)

    monkeypatch.setattr(rmiddleware, "prepare_on_nodes", on_nodes(prepare))
    app, models, calls, gate = serving_app(monkeypatch)
    install_routes(app, str(tmp_path), "/base", "s3://bucket/skyrl-checkpoints")
    app.init_state()

    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            body = {"model": "model_ab_ckpt", "prompt": [1, 2]}
            missing = await client.post("/v1/completions", json=body)
            wrong = await client.post("/v1/completions", json=body, headers={"Authorization": "Bearer nope"})
            assert missing.status_code == wrong.status_code == 401
            assert prepared == []  # Rejected before resolution: no refresh started.
            ok = await client.post("/v1/completions", json=body, headers={"Authorization": "Bearer secret"})
            assert ok.status_code == 200 and ok.json()["model"] == "model_ab_ckpt"
            assert prepared == ["model_ab_ckpt"]

    asyncio.run(run())


# --- Multi-node preparation ------------------------------------------------------


def test_acknowledgements_identify_workers_by_host_and_pid():
    same_pid = [{"host": host, "pid": 7, "version": "v"} for host in ("head", "node-1")]
    assert rmiddleware.check_acknowledgements(same_pid, 2, "v", "staging") == {("head", 7), ("node-1", 7)}
    with pytest.raises(RuntimeError, match="Missing staging"):
        rmiddleware.check_acknowledgements([{"host": "head", "pid": 7, "version": "v"}] * 2, 2, "v", "staging")


def polled_workers(rounds):
    """all_workers stand-in returning one status per call from ``rounds``, recording each call."""
    calls = []

    async def workers(engine, method, *args):
        calls.append((method, args))
        states = rounds[min(len(calls), len(rounds)) - 1]
        return [{"host": f"node-{i}", "pid": 1, "version": args[0], **state} for i, state in enumerate(states)]

    return workers, calls


def test_preparation_polls_every_worker_until_all_nodes_are_ready(monkeypatch):
    preparing, ready = {"state": "preparing"}, {"state": "ready", "checkpoint": "/m/v"}
    workers, calls = polled_workers([[preparing, preparing], [ready, preparing], [ready, ready]])
    monkeypatch.setattr(rmiddleware, "all_workers", workers)
    statuses = asyncio.run(rmiddleware.prepare_on_nodes(None, "model_ab_step-1", 2, poll=0))
    assert [s["state"] for s in statuses] == ["ready", "ready"] and len(calls) == 3
    # Every poll names one attempt, so workers reread that attempt's result files.
    assert {args for _, args in calls} == {("model_ab_step-1", calls[0][1][1], None)}
    workers, again = polled_workers([[ready, ready]])
    monkeypatch.setattr(rmiddleware, "all_workers", workers)
    asyncio.run(rmiddleware.prepare_on_nodes(None, "model_ab_step-1", 2, poll=0))
    assert again[0][1][1] != calls[0][1][1]  # A retry is a new attempt.


@pytest.mark.parametrize("not_found,error", [(True, LookupError), (False, RuntimeError)])
def test_preparation_failure_on_any_node_names_the_node(monkeypatch, not_found, error):
    failed = {"state": "failed", "error": "ValueError: corrupt adapter", "not_found": not_found}
    workers, _ = polled_workers([[{"state": "ready"}, failed]])
    monkeypatch.setattr(rmiddleware, "all_workers", workers)
    with pytest.raises(error, match="node-1: ValueError: corrupt adapter"):
        asyncio.run(rmiddleware.prepare_on_nodes(None, "model_ab_step-1", 2, poll=0))


def test_preparation_times_out_and_rejects_missing_workers(monkeypatch):
    workers, _ = polled_workers([[{"state": "preparing"}]])
    monkeypatch.setattr(rmiddleware, "all_workers", workers)
    with pytest.raises(TimeoutError):
        asyncio.run(rmiddleware.prepare_on_nodes(None, "model_ab_step-1", 1, poll=0, timeout=0))
    with pytest.raises(RuntimeError, match="Missing preparation"):
        asyncio.run(rmiddleware.prepare_on_nodes(None, "model_ab_step-1", 2, poll=0))


def test_the_node_leader_starts_preparation_and_reports_a_crash(monkeypatch, tmp_path):
    started, exit_codes, threads = [], [], []

    class Crashing:
        def __init__(self, argv, env):
            started.append(argv[3])
            threads.append((env["OMP_NUM_THREADS"], env["MKL_NUM_THREADS"]))

        def poll(self):
            return exit_codes[-1] if exit_codes else None

    monkeypatch.setattr(rprepare.subprocess, "Popen", Crashing)
    leader, attempt = rprepare.NodePreparation(3), "0" * 32
    # Other workers on the node only read the leader's result.
    assert rprepare.node_status(tmp_path, "model_ab_step-1", attempt) == {"state": "preparing"}
    assert started == []
    assert rprepare.node_status(tmp_path, "model_ab_step-1", attempt, leader=leader) == {"state": "preparing"}
    assert rprepare.node_status(tmp_path, "model_ab_step-1", attempt, leader=leader) == {"state": "preparing"}
    assert started == ["model_ab_step-1"]
    # A new attempt waits for the running child rather than merging alongside it.
    assert rprepare.node_status(tmp_path, "model_ab_step-1", "1" * 32, "full", leader) == {"state": "preparing"}
    assert started == ["model_ab_step-1"]
    exit_codes.append(-9)  # Killed (for example, out of memory) before writing its status.
    assert rprepare.node_status(tmp_path, "model_ab_step-1", attempt) == {"state": "preparing"}
    status = rprepare.node_status(tmp_path, "model_ab_step-1", attempt, leader=leader)
    assert status == {"state": "failed", "error": "Preparation exited with code -9"}
    assert rprepare.node_status(tmp_path, "model_ab_step-1", attempt, leader=leader)["state"] == "failed"
    assert started == ["model_ab_step-1"]  # A finished attempt is not restarted.
    # The waiting attempt starts the next time it is polled.
    assert rprepare.node_status(tmp_path, "model_ab_step-1", "1" * 32, "full", leader) == {"state": "preparing"}
    assert started == ["model_ab_step-1", "model_ab_step-1"]
    assert threads == [("3", "3")] * 2  # Not the worker's own thread count, which the child would inherit.


@pytest.mark.parametrize(
    ("local_engine", "local_rank", "leads"),
    [(None, 0, True), (0, 0, True), (0, 1, False), (1, 0, False), (3, 2, False)],
)
def test_the_node_leader_is_rank_0_of_the_nodes_first_engine(local_engine, local_rank, leads):
    worker = rworker.WeightRefreshWorker()
    worker.local_rank = local_rank
    worker.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_rank_local=local_engine))
    assert worker.leads_node() is leads


def test_prepare_entry_point_runs_standalone_and_reports_failures(tmp_path):
    """``python -m skyrl_sampler.prepare`` runs with only the serving folder on PYTHONPATH."""
    status = tmp_path / ".refresh-model_ab_step-1-status.json"
    env = {key: value for key, value in os.environ.items() if not key.startswith("ART_") and key != "PYTHONPATH"}
    env.update(
        {
            "PYTHONPATH": str(SERVING),
            "ART_MERGED_CHECKPOINTS_DIR": str(tmp_path),
            "ART_BASE_CHECKPOINT": str(tmp_path / "missing-base"),
            "ART_TRAINER_CHECKPOINTS_URI": "s3://bucket/skyrl-checkpoints",
        }
    )
    child = [sys.executable, "-m", "skyrl_sampler.prepare"]
    result = subprocess.run(
        [*child, "model_ab_step-1", str(status)], env=env, capture_output=True, text=True, cwd=tmp_path
    )
    assert result.returncode == 1, result.stderr
    failure = json.loads(status.read_text())
    assert failure["state"] == "failed" and "FileNotFoundError" in failure["error"]
    usage = subprocess.run([*child, "merge"], env=env, capture_output=True, text=True, cwd=tmp_path)
    assert usage.returncode != 0 and "usage" in usage.stderr


def test_release_removes_only_the_replaced_version_and_never_the_base(tmp_path):
    base = tmp_path / "base-inside-root"
    for name in ("old", "old-b", "base-inside-root"):
        (tmp_path / name).mkdir()
    for name in ("old", "old-b"):
        rprepare.write_status(rprepare.status_path(tmp_path, name, "a" * 32), {"state": "ready"})
    rprepare.release_node(tmp_path, base, "old")
    assert sorted(p.name for p in tmp_path.iterdir()) == [rprepare.STATUS_DIR, "base-inside-root", "old-b"]
    assert [p.name for p in (tmp_path / rprepare.STATUS_DIR).iterdir()] == ["old-b"]
    rprepare.release_node(tmp_path, base, "base-inside-root")
    assert base.is_dir()
    rprepare.release_node(tmp_path, base, "../outside")
    assert (tmp_path / "old-b").is_dir()


# --- Rollout affinity ------------------------------------------------------------

SHADOW = "sess-1:sample:0"  # A Tinker sampling session ID; shadow copies use seq_id blocks >= 1.


def header(block, seq=0, session=SHADOW):
    return f"{session}:{block * rmiddleware.SEQ_ID_BLOCK + seq}"


def test_a_rollouts_turns_map_to_one_replica_and_rollouts_spread_out():
    turns = {rmiddleware.replica_for(header(7, seq), 16) for seq in range(50)}
    assert len(turns) == 1 and 0 <= turns.pop() < 16
    # Stable across processes and restarts (not Python's salted hash).
    assert rmiddleware.replica_for(header(7), 16) == rmiddleware.replica_for(header(7, 999), 16)
    spread = {rmiddleware.replica_for(header(block), 16) for block in range(1, 400)}
    assert len(spread) == 16
    assert rmiddleware.replica_for(header(7, session="sess-2:sample:0"), 1 << 30) != rmiddleware.replica_for(
        header(7), 1 << 30
    )


@pytest.mark.parametrize(
    "value,replicas",
    [
        (header(0, 5), 16),  # Ordinary client: shared by many requests, so load-balance it.
        (header(7), 1),  # One replica: nothing to choose.
        ("", 16),
        ("no-seq", 16),
        ("sess:abc", 16),
        (":2000000000", 16),
    ],
)
def test_requests_without_a_rollout_key_keep_load_based_routing(value, replicas):
    assert rmiddleware.replica_for(value, replicas) is None


def test_route_headers_adds_a_rank_without_overriding_the_client():
    base = [(b"content-type", b"application/json")]
    routed = rmiddleware.route_headers([*base, (b"X-Session-ID", header(7).encode())], 16)
    rank = dict(routed)[b"x-data-parallel-rank"]
    assert int(rank) == rmiddleware.replica_for(header(7), 16)
    pinned = [*base, (b"x-session-id", header(7).encode()), (b"X-Data-Parallel-Rank", b"3")]
    assert rmiddleware.route_headers(pinned, 16) == pinned
    assert rmiddleware.route_headers(base, 16) == base


def test_sampling_requests_reach_vllm_with_the_rollouts_replica(monkeypatch, tmp_path):
    httpx = pytest.importorskip("httpx")
    app, _, _, _ = serving_app(monkeypatch)  # Three data-parallel replicas.
    install_routes(app, str(tmp_path), "/base", "s3://bucket/skyrl-checkpoints")
    app.init_state()

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            body = {"model": "base", "prompt": [1, 2]}
            ranks = []
            for seq in range(3):
                turn = await client.post("/v1/completions", json=body, headers={"X-Session-ID": header(7, seq)})
                ranks.append(turn.json()["rank"])
            assert ranks == [str(rmiddleware.replica_for(header(7), 3))] * 3
            plain = await client.post("/v1/completions", json=body, headers={"X-Session-ID": header(0, 4)})
            assert plain.json()["rank"] is None

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["delta", "full"])
def test_merge_rejects_an_adapter_whose_tensors_do_not_match_the_base(tmp_path, mode):
    """A trainer naming adapter tensors other than the base checkpoint's must fail, not serve the base."""
    pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file

    base_path, adapter_path = tiny_base_and_adapter(tmp_path)
    weights = adapter_path / "adapter_model.safetensors"
    tensors = load_file(weights)
    # A VLM-style name for a text-only base (or the reverse) names no base checkpoint tensor.
    save_file({k.replace("model.layers", "model.language_model.layers"): v for k, v in tensors.items()}, weights)
    with pytest.raises(ValueError, match="names no base checkpoint tensor"):
        rmerge.merge_adapter(base_path, adapter_path, tmp_path / "out-renamed", mode=mode)
    save_file(dict(list(tensors.items())[:-1]), weights)
    with pytest.raises(ValueError, match="lora_A and lora_B"):
        rmerge.merge_adapter(base_path, adapter_path, tmp_path / "out-missing", mode=mode)


@pytest.mark.parametrize(
    ("settings", "error"),
    [
        ({"use_dora": True}, "use_dora"),
        ({"bias": "all"}, "bias"),
        ({"lora_bias": True}, "lora_bias"),
        ({"modules_to_save": ["lm_head"]}, "modules_to_save"),
        ({"rank_pattern": {"q_proj": 4}}, "rank_pattern"),
        ({"alpha_pattern": {"q_proj": 4}}, "alpha_pattern"),
        ({"peft_type": "LOHA"}, "LoRA adapters only"),
    ],
)
def test_lora_config_rejects_settings_that_change_the_merge(tmp_path, settings, error):
    pytest.importorskip("peft")
    (tmp_path / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 2, **settings}))
    with pytest.raises(ValueError, match=error):
        rmerge.lora_config(tmp_path)


def test_lora_config_uses_peft_defaults_and_accepts_newer_keys(tmp_path):
    pytest.importorskip("peft")
    config = {"peft_type": "LORA", "r": 2, "a_setting_from_a_newer_peft": 1}
    (tmp_path / "adapter_config.json").write_text(json.dumps(config))
    assert rmerge.lora_config(tmp_path).lora_alpha == 8  # PEFT's default, not r.


def test_adapter_targets_are_the_base_checkpoint_tensor_names(tmp_path):
    """Megatron-Bridge names a Qwen3.5/3.6 VLM's adapter by the checkpoint's own tensor names."""
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 2}))
    module = "model.language_model.layers.3.self_attn.q_proj"
    save_file(
        {
            f"base_model.model.{module}.lora_A.weight": torch.ones(2, 4),
            f"base_model.model.{module}.lora_B.weight": torch.ones(6, 2),
        },
        adapter / "adapter_model.safetensors",
    )
    targets, scaling = rmerge.adapter_targets(adapter, {f"{module}.weight": "a.safetensors"})
    assert list(targets) == [f"{module}.weight"] and scaling == 1.0
    # No renaming: text-model names (model.layers.N) do not match a VLM checkpoint.
    with pytest.raises(ValueError, match="names no base checkpoint tensor"):
        rmerge.adapter_targets(adapter, {"model.layers.3.self_attn.q_proj.weight": "a.safetensors"})


# --- Delta refresh ----------------------------------------------------------------


def tiny_base_and_adapter(tmp_path, **lora):
    """A tiny Llama base checkpoint and a trained-looking PEFT adapter on q/k/v/o."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4
    )
    base_path, adapter_path = tmp_path / "base", tmp_path / "adapter"
    # Small shards, so a full merge has shards with and without target tensors.
    LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(base_path, max_shard_size="20KB")
    options = {"r": 4, "lora_alpha": 8, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"], **lora}
    peft_model = get_peft_model(
        LlamaForCausalLM.from_pretrained(base_path, dtype=torch.bfloat16), LoraConfig(**options)
    )
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.normal_()
    peft_model.save_pretrained(adapter_path)
    return base_path, adapter_path


def peft_reference(base_path, adapter_path):
    import torch
    from peft import PeftModel
    from transformers import LlamaForCausalLM

    base = LlamaForCausalLM.from_pretrained(base_path, dtype=torch.bfloat16)
    return PeftModel.from_pretrained(base, adapter_path).merge_and_unload(safe_merge=True).state_dict()


def assert_published(root, out, mode):
    """A merge publishes weights only, with its layout's marker, and removes its temporary directory."""
    files = {p.name for p in out.iterdir()}
    assert not files & {"adapter", "config.json", "tokenizer.json", "generation_config.json"}
    assert (rmerge.DELTA_MARKER in files) == (mode == "delta")
    assert (rmerge.WEIGHT_INDEX in files) == (mode == "full")
    assert any(out.glob("*.safetensors")) and not list(root.glob(".merge-*"))


def test_delta_merge_matches_peft_merge_exactly(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file

    base_path, adapter_path = tiny_base_and_adapter(tmp_path)
    names = rmerge.merge_adapter(base_path, adapter_path, tmp_path / "delta", mode="delta")
    assert len(names) == 8 and all(
        n.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight")) for n in names
    )
    delta = load_file(tmp_path / "delta" / "model.safetensors")
    reference = peft_reference(base_path, adapter_path)
    assert set(delta) == set(names)
    assert all(torch.equal(delta[name], reference[name]) for name in names)
    assert rmerge.delta_names(tmp_path / "delta") == set(names)
    assert rmerge.delta_names(base_path) is None
    assert_published(tmp_path, tmp_path / "delta", mode="delta")


def test_full_merge_matches_peft_in_the_base_layout_and_links_unchanged_shards(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors import safe_open

    base_path, adapter_path = tiny_base_and_adapter(tmp_path)
    out = tmp_path / "full"
    names = rmerge.merge_adapter(base_path, adapter_path, out)
    weight_map = rmerge.checkpoint_weight_map(base_path)
    assert rmerge.checkpoint_weight_map(out) == weight_map
    reference = peft_reference(base_path, adapter_path)
    merged = {}
    for file_name in set(weight_map.values()):
        with safe_open(str(out / file_name), framework="pt") as f:
            merged.update({name: f.get_tensor(name) for name in f.keys()})
    assert merged.keys() == reference.keys()
    assert all(torch.equal(merged[name], reference[name]) for name in reference)
    changed = {weight_map[name] for name in names}
    unchanged = set(weight_map.values()) - changed
    assert changed and unchanged
    for file_name in unchanged:
        assert (out / file_name).stat().st_ino == (base_path / file_name).stat().st_ino
    for file_name in changed:
        assert (out / file_name).stat().st_ino != (base_path / file_name).stat().st_ino
    assert rmerge.delta_names(out) is None
    assert_published(tmp_path, out, mode="full")


@pytest.mark.parametrize("change", ["dora", "missing_b", "extra_tensor"])
def test_merges_reject_adapters_other_than_plain_lora(tmp_path, change):
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file

    base_path, adapter_path = tiny_base_and_adapter(tmp_path)
    weights = adapter_path / "adapter_model.safetensors"
    tensors = load_file(weights)
    if change == "dora":
        config = json.loads((adapter_path / "adapter_config.json").read_text())
        (adapter_path / "adapter_config.json").write_text(json.dumps({**config, "use_dora": True}))
    elif change == "missing_b":
        save_file({k: v for k, v in tensors.items() if not k.endswith("q_proj.lora_B.weight")}, weights)
    else:
        save_file({**tensors, "base_model.model.lm_head.weight": torch.ones(1)}, weights)
    for mode in ("delta", "full"):
        with pytest.raises(ValueError):
            rmerge.merge_adapter(base_path, adapter_path, tmp_path / mode, mode=mode)
        assert not (tmp_path / mode).exists()


@pytest.mark.parametrize("missing", ["adapter_config.json", "adapter_model.safetensors"])
def test_merge_names_a_file_missing_from_the_adapter(tmp_path, missing):
    pytest.importorskip("torch")
    base_path, adapter_path = tiny_base_and_adapter(tmp_path)
    (adapter_path / missing).unlink()
    with pytest.raises(ValueError, match=missing):
        rmerge.merge_adapter(base_path, adapter_path, tmp_path / "out")


def test_delta_subset_requires_whole_packed_parameters():
    attn = "model.language_model.layers.3.self_attn."
    mappings = {
        "layers.3.self_attn.qkv_proj_weight": [attn + "q_proj.weight", attn + "k_proj.weight", attn + "v_proj.weight"],
        "layers.3.self_attn.o_proj_weight": [attn + "o_proj.weight"],
        "layers.3.mlp.up_proj_weight": ["model.language_model.layers.3.mlp.up_proj.weight"],
    }
    full = {attn + p + "_proj.weight" for p in "qkvo"}
    assert set(rworker.delta_subset(mappings, full)) == {
        "layers.3.self_attn.qkv_proj_weight",
        "layers.3.self_attn.o_proj_weight",
    }
    with pytest.raises(ValueError, match="do not fill whole parameters"):
        rworker.delta_subset(mappings, {attn + "q_proj.weight", attn + "o_proj.weight"})


def test_refresh_mode_setting_is_validated(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    env = {
        "ART_MERGED_CHECKPOINTS_DIR": str(tmp_path),
        "ART_BASE_CHECKPOINT": str(base),
        "ART_TRAINER_CHECKPOINTS_URI": "s3://b/p",
    }
    assert rconfig.load_settings(env).mode == "delta"
    assert rconfig.load_settings({**env, "ART_WEIGHT_REFRESH_MODE": "full"}).mode == "full"
    with pytest.raises(ValueError, match="ART_WEIGHT_REFRESH_MODE"):
        rconfig.load_settings({**env, "ART_WEIGHT_REFRESH_MODE": "fast"})


def test_prepare_threads_setting_defaults_to_half_the_cpus_and_is_validated(monkeypatch, tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    env = {
        "ART_MERGED_CHECKPOINTS_DIR": str(tmp_path),
        "ART_BASE_CHECKPOINT": str(base),
        "ART_TRAINER_CHECKPOINTS_URI": "s3://b/p",
    }
    monkeypatch.setattr(rconfig.os, "cpu_count", lambda: 192)
    assert rconfig.load_settings(env).prepare_threads == 96
    monkeypatch.setattr(rconfig.os, "cpu_count", lambda: 1)
    assert rconfig.load_settings(env).prepare_threads == 1
    assert rconfig.load_settings({**env, "ART_PREPARE_THREADS": "48"}).prepare_threads == 48
    for value in ("0", "-4", "four"):
        with pytest.raises(ValueError, match="ART_PREPARE_THREADS"):
            rconfig.load_settings({**env, "ART_PREPARE_THREADS": value})


# --- Checks against the resident model before requests are blocked ---------------


def test_preparation_switches_every_node_to_a_full_merge_when_a_delta_cannot_be_applied(monkeypatch, capsys):
    ready, unsupported = {"state": "ready"}, {"state": "delta_unsupported", "error": "ValueError: partial qkv"}
    workers, calls = polled_workers([[ready, unsupported], [{"state": "preparing"}] * 2, [ready, ready]])
    monkeypatch.setattr(rmiddleware, "all_workers", workers)
    statuses = asyncio.run(rmiddleware.prepare_on_nodes(None, "model_ab_step-1", 2, poll=0))
    assert [s["state"] for s in statuses] == ["ready", "ready"]
    (_, first), (_, second), (_, third) = calls
    assert first[2] is None and second[2] == third[2] == "full"
    assert second[1] == third[1] != first[1]  # The full merge is a new attempt on every node.
    assert "weight_refresh_full_merge" in capsys.readouterr().out
    # A full merge is never reported as a delta; if it were, preparation fails instead of looping.
    workers, _ = polled_workers([[unsupported, unsupported]])
    monkeypatch.setattr(rmiddleware, "all_workers", workers)
    with pytest.raises(RuntimeError, match="reported as a delta"):
        asyncio.run(rmiddleware.prepare_on_nodes(None, "model_ab_step-1", 2, poll=0))


def test_an_unusable_delta_is_replaced_by_a_full_merge_on_every_node_before_pausing(monkeypatch, tmp_path):
    httpx = pytest.importorskip("httpx")

    FakeChild.started, FakeChild.modes = [], []

    def prepare(version, *, base_checkpoint, merged_dir, mode="full", **kwargs):
        target = Path(merged_dir) / version
        if target.exists():
            shutil.rmtree(target)
        target.mkdir()
        (target / "model.safetensors").write_bytes(version.encode())
        if mode == "delta":
            (target / "art-delta.json").write_text(json.dumps({"base_tensors": ["w"]}))
        return target

    monkeypatch.setattr(rprepare, "prepare_adapter", prepare)
    nodes = [node(tmp_path, "head"), node(tmp_path, "node-1")]
    dispatch = node_workers(monkeypatch, nodes, per_node=4)  # TP4, one replica per node.
    order = []

    def cannot_apply(changed):
        raise ValueError("Delta tensors do not fill whole parameters: ['k_proj.weight']")

    # Only the head's model cannot apply this delta; every node must still switch to a full merge.
    for worker in dispatch.workers:
        head = worker._art_settings is nodes[0]
        worker.delta_plan = cannot_apply if head else (lambda changed: {"w": "w"})

    async def recorded(engine, method, *args):
        order.append(method)
        return await dispatch(engine, method, *args)

    app, models, calls, _ = serving_app(monkeypatch, recorded)
    install_routes(app, nodes[0].merged_dir, nodes[0].base_checkpoint, "s3://bucket/skyrl-checkpoints")
    app.init_state()
    app.state.engine_client.engine_core.core_engines = [0, 1]
    original_pause = app.state.engine_client.pause_generation

    async def pause(**kwargs):
        order.append("pause")
        await original_pause(**kwargs)

    app.state.engine_client.pause_generation = pause

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            response = await sample(client, "model_ab12cd34_step-1")
            assert response.status_code == 200, response.json()

    asyncio.run(scenario())
    # Delta first, then a full merge on both nodes, all before serving was paused.
    assert FakeChild.modes == [None, None, "full", "full"]
    assert order.index("pause") > max(i for i, m in enumerate(order) if m == "prepare_checkpoint")
    for settings in nodes:
        checkpoint = Path(settings.merged_dir) / "model_ab12cd34_step-1"
        assert checkpoint.is_dir() and not (checkpoint / "art-delta.json").exists()


def test_prepare_adapter_replaces_an_unused_delta_only_for_a_full_merge(monkeypatch, tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    root = tmp_path / "merged"
    root.mkdir()
    delta = root / "model_ab_step-1"
    delta.mkdir()
    (delta / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    (delta / "art-delta.json").write_text(json.dumps({"base_tensors": ["w"]}))
    merged = []

    def merge(base_path, adapter_path, output_path, mode="full"):
        merged.append(mode)
        output_path.mkdir()
        (output_path / "config.json").write_text("{}")
        return output_path

    monkeypatch.setattr(rprepare, "merge_adapter", merge)
    monkeypatch.setattr(rprepare, "sampler_checkpoint_key", lambda version, prefix, client: ("bucket", "key"))

    class Client:
        def get_object(self, **kwargs):
            raise AssertionError("an existing delta is reused in delta mode")

    options = dict(
        base_checkpoint=str(base), merged_dir=root, trainer_checkpoints_uri="s3://bucket/skyrl", client=Client()
    )
    assert rprepare.prepare_adapter("model_ab_step-1", mode="delta", **options) == delta
    assert (delta / "art-delta.json").exists() and merged == []
    # A full merge removes the delta and merges again (the download is stubbed to fail here).
    with pytest.raises(AssertionError, match="reused in delta mode"):
        rprepare.prepare_adapter("model_ab_step-1", mode="full", **options)
    assert not delta.exists()


class ResidentModel:
    """Stand-in for the Neuron model class: named parameters with the given dtypes."""

    dtypes = {}

    def __init__(self, config):
        self.config = config

    def load_weights(self, checkpoint, device, *args):
        raise AssertionError("delta_plan uses the captured mappings")

    def named_parameters(self):
        import torch

        return [(name, torch.zeros(1, dtype=dtype)) for name, dtype in self.dtypes.items()]


def delta_worker(monkeypatch, dtypes, captures):
    torch = pytest.importorskip("torch")
    ResidentModel.dtypes = {name: getattr(torch, dtype) for name, dtype in dtypes.items()}

    def mappings(staged, base_checkpoint):
        captures.append((staged, base_checkpoint))
        return {"layers.0.qkv.weight": ["q.weight", "k.weight", "v.weight"], "layers.0.o.weight": ["o.weight"]}

    monkeypatch.setattr(rneuron, "weight_mappings", mappings)
    worker = rworker.WeightRefreshWorker()
    worker._art_settings = SimpleNamespace(base_checkpoint="/base")
    worker.model_runner = SimpleNamespace(model=ResidentModel(None), drafter=None, vision_neuron_config=None)
    return worker


def test_delta_plan_checks_packing_earlier_deltas_and_dtypes_and_captures_mappings_once(monkeypatch):
    captures = []
    dtypes = {"layers.0.qkv.weight": "bfloat16", "layers.0.o.weight": "bfloat16"}
    worker = delta_worker(monkeypatch, dtypes, captures)
    everything = {"q.weight", "k.weight", "v.weight", "o.weight"}
    assert set(worker.delta_plan(everything)) == set(dtypes)
    with pytest.raises(ValueError, match="whole parameters"):
        worker.delta_plan({"q.weight", "v.weight", "o.weight"})  # No k: [q|gate, k, v] is packed.
    worker._art_delta_parameters = frozenset(dtypes)
    with pytest.raises(ValueError, match="earlier version changed"):
        worker.delta_plan({"o.weight"})
    assert len(captures) == 1 and captures[0][1] == "/base"  # Captured once per worker, against the base.
    worker = delta_worker(monkeypatch, {**dtypes, "layers.0.o.weight": "float8_e4m3fn"}, [])
    with pytest.raises(ValueError, match="float parameters only"):
        worker.delta_plan(everything)


def test_prepare_checkpoint_reports_an_unusable_delta_and_fails_on_an_unsupported_model(monkeypatch, tmp_path):
    worker = delta_worker(monkeypatch, {"layers.0.o.weight": "bfloat16"}, [])
    root = tmp_path / "merged"
    checkpoint = root / "model_ab_step-1"
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    (checkpoint / "art-delta.json").write_text(json.dumps({"base_tensors": ["q.weight", "o.weight"]}))
    worker.rank, worker._art_settings = 0, SimpleNamespace(merged_dir=str(root), base_checkpoint="/base")
    ready = {"state": "ready", "checkpoint": str(checkpoint)}
    monkeypatch.setattr(rworker, "node_status", lambda root, version, attempt, mode, leader: ready)
    worker.leads_node = lambda: False
    status = worker.prepare_checkpoint("model_ab_step-1", "a" * 32)
    assert status["state"] == "delta_unsupported" and "whole parameters" in status["error"]
    # Model and serving checks are not delta-specific: they fail the preparation, before any pause.
    worker.model_runner.drafter = object()
    with pytest.raises(ValueError, match="non-speculative"):
        worker.prepare_checkpoint("model_ab_step-1", "a" * 32)


class SafetensorsCheckpoint:
    """The checkpoint class FusedModel's module (this one) loads through, like vLLM-Neuron's (unsharded)."""

    def __init__(self, path, cache_dir=None):
        from safetensors import safe_open

        self._open_safetensor_files = {str(p): safe_open(str(p), "pt") for p in Path(path).glob("*.safetensors")}
        self._tensor_name_to_file = {k: f for f, h in self._open_safetensor_files.items() for k in h.keys()}

    def load_sharded(self, rank, world_size, model, mappings, device, strict=True):
        state = {}
        for name, _ in model.named_parameters():
            key = mappings.get(name, name)
            if key in self._tensor_name_to_file:
                state[name] = self._open_safetensor_files[self._tensor_name_to_file[key]].get_tensor(key)
        return SimpleNamespace(state_dict=state, missing_keys=[], unexpected_keys=[])

    def load_sharded_pipelined(self, rank, world_size, model, mappings, device, dtype_override=None, strict=True):
        return self.load_sharded(rank, world_size, model, mappings, device, strict)


def fused_model_class():
    torch = pytest.importorskip("torch")

    class FusedModel(torch.nn.Module):
        """Builds a fused [query, k, v] and a gate from an interleaved q_proj after the mapped load, as
        vLLM-Neuron's Qwen3.5 does."""

        rank, world_size = 0, 1

        def __init__(self, config):
            super().__init__()
            self.config = config
            for name, shape in {"o": (2, 2), "up": (2, 2), "qkv": (2, 6), "gate": (2, 2)}.items():
                setattr(self, name, torch.nn.Parameter(torch.empty(shape)))

        def load_weights(self, path, device, cache_dir):
            checkpoint = SafetensorsCheckpoint(path, cache_dir)
            state = checkpoint.load_sharded_pipelined(0, 1, self, {"o": "o_proj", "up": "up_proj"}, device).state_dict

            def read(key):
                return checkpoint._open_safetensor_files[checkpoint._tensor_name_to_file[key]].get_tensor(key)

            q = read("q_proj").reshape(1, 4, 2)  # One head: query rows, then gate rows.
            k, v = read("k_proj"), read("v_proj")
            state["qkv"] = torch.cat([q[:, :2].reshape(2, 2), k, v]).T
            state["gate"] = q[:, 2:].reshape(2, 2).T
            for name, tensor in state.items():
                if tensor.dtype != self.config.torch_dtype:
                    state[name] = tensor.to(self.config.torch_dtype)
            self.load_state_dict(state, strict=False, assign=True)

    FusedModel.__module__ = __name__
    return FusedModel


def test_delta_load_follows_the_models_post_processing(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    FusedModel = fused_model_class()
    config = SimpleNamespace(torch_dtype=torch.float32)
    shapes = {"q_proj": (4, 2), "k_proj": (2, 2), "v_proj": (2, 2), "o_proj": (2, 2), "up_proj": (2, 2)}
    base = {name: torch.randn(shape, dtype=torch.bfloat16) for name, shape in shapes.items()}
    delta = {name: torch.randn(shapes[name], dtype=torch.bfloat16) for name in ("q_proj", "k_proj", "v_proj", "o_proj")}
    for directory, tensors in (("base", base), ("delta", delta), ("full", {**base, **delta})):
        (tmp_path / directory).mkdir()
        save_file(tensors, str(tmp_path / directory / "model.safetensors"))

    with torch.device("meta"):
        staged = FusedModel(config)
    sources = rneuron.weight_mappings(staged, str(tmp_path / "base"))
    qkv = ["q_proj", "k_proj", "v_proj"]
    assert sources == {"o": ["o_proj"], "up": ["up_proj"], "qkv": qkv, "gate": qkv}
    plan = rworker.delta_subset(sources, set(delta))
    assert set(plan) == {"o", "qkv", "gate"}
    with pytest.raises(ValueError, match="whole parameters"):
        rworker.delta_subset(sources, {"q_proj", "o_proj"})

    tensors = rneuron.load_delta(rneuron.empty_copy(staged), str(tmp_path / "delta"), plan, str(tmp_path / "base"))
    expected = FusedModel(config)
    expected.load_weights(str(tmp_path / "full"), torch.device("cpu"), None)
    assert set(tensors) == set(plan)
    for name, tensor in tensors.items():
        assert torch.equal(tensor, getattr(expected, name).detach()), name
    # The staged copies keep no weights, and the module's checkpoint class is restored.
    assert all(param.is_meta for param in staged.parameters()) and "load_state_dict" not in vars(staged)
    assert sys.modules[__name__].SafetensorsCheckpoint is SafetensorsCheckpoint


def test_preparation_child_accepts_a_refresh_mode(tmp_path):
    with pytest.raises(SystemExit, match="usage"):
        rprepare.main(["model_ab_step-1", str(tmp_path / "status.json"), "partial"])
    status = rprepare.node_status(tmp_path, "model_ab_step-1", "a" * 32, "partial")
    assert status["state"] == "failed" and "mode" in status["error"]


def test_sampled_logprobs_only_setting_is_validated(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    env = {
        "ART_MERGED_CHECKPOINTS_DIR": str(tmp_path),
        "ART_BASE_CHECKPOINT": str(base),
        "ART_TRAINER_CHECKPOINTS_URI": "s3://bucket/skyrl-checkpoints",
    }
    assert rconfig.load_settings(env).sampled_logprobs_only is False
    assert rconfig.load_settings({**env, "ART_SAMPLED_LOGPROBS_ONLY": "1"}).sampled_logprobs_only is True
    with pytest.raises(ValueError, match="ART_SAMPLED_LOGPROBS_ONLY"):
        rconfig.load_settings({**env, "ART_SAMPLED_LOGPROBS_ONLY": "yes"})


class PlatformRefreshWorker(rworker.WeightRefreshWorker):
    """A platform's subclass, as another vLLM platform would install it."""


def test_worker_extension_may_be_a_platform_subclass():
    assert rmiddleware.is_refresh_worker("skyrl_sampler.WeightRefreshWorker")
    assert rmiddleware.is_refresh_worker(f"{__name__}.PlatformRefreshWorker")
    for name in ("", "skyrl_sampler.ModelResolver", "skyrl_sampler.Missing", "missing_module.WeightRefreshWorker"):
        assert not rmiddleware.is_refresh_worker(name)


def test_platform_checks_go_through_the_workers_loader():
    calls = []
    loader = SimpleNamespace(
        has_encoder=lambda runner: calls.append("has_encoder") or False,
        check_serving_mode=lambda runner: calls.append("check_serving_mode"),
    )
    model = SimpleNamespace(load_weights=lambda *args: None, config=None)
    worker = PlatformRefreshWorker()
    worker.loader, worker.model_runner = loader, SimpleNamespace(model=model)  # No Neuron runner attributes.
    worker.supply_encoder_cache_reset()
    worker.reset_encoder_cache()
    assert worker.resident_model() is model
    assert calls == ["has_encoder", "check_serving_mode"]


def mix_in(worker_class, extension):
    """What vLLM's ``WorkerWrapperBase.init_worker`` does with ``--worker-extension-cls``.

    It refuses an extension that defines any non-dunder attribute of the worker class, then makes
    the extension a base of the worker class.
    """
    conflicts = [name for name in dir(extension) if not name.startswith("__") and hasattr(worker_class, name)]
    if conflicts:
        raise AssertionError(f"Worker class {worker_class} already has an attribute {conflicts[0]}")
    worker_class.__bases__ = (*worker_class.__bases__, extension)
    return worker_class


@pytest.mark.parametrize("extension", [rworker.WeightRefreshWorker, PlatformRefreshWorker])
@pytest.mark.parametrize("own_reset", [True, False])
def test_extension_mixes_into_workers_with_or_without_their_own_encoder_cache_reset(extension, own_reset):
    """vLLM's GPU worker defines reset_encoder_cache, as do vLLM-Neuron workers newer than 0.29's."""
    calls = []

    class WorkerBase:  # vLLM's WorkerBase; a base other than object, as for every vLLM worker
        pass

    namespace = {"reset_encoder_cache": lambda self: calls.append("own")} if own_reset else {}
    worker_class = mix_in(type("PlatformWorker", (WorkerBase,), namespace), extension)
    worker = worker_class()
    worker.model_runner = SimpleNamespace()
    worker.supply_encoder_cache_reset()
    worker.reset_encoder_cache()
    assert calls == (["own"] if own_reset else [])
    # A worker without its own method gets this worker's, for itself only.
    assert ("reset_encoder_cache" in vars(worker)) is not own_reset
    assert ("reset_encoder_cache" in vars(worker_class)) is own_reset


def test_preparation_supplies_the_encoder_cache_reset_before_the_refresh_pauses(monkeypatch, tmp_path):
    """The refresh pauses with clear_cache=True only after every worker answered prepare_checkpoint."""
    monkeypatch.setattr(rworker, "node_status", lambda *args: {"state": "preparing"})
    worker = rworker.WeightRefreshWorker()
    worker.rank, worker.local_rank, worker.model_runner = 0, 1, SimpleNamespace()
    worker._art_settings = SimpleNamespace(merged_dir=str(tmp_path))
    worker.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_rank_local=0))
    assert not hasattr(worker, "reset_encoder_cache")
    assert worker.prepare_checkpoint("model_ab_step-1", "1" * 32)["state"] == "preparing"
    worker.reset_encoder_cache()
