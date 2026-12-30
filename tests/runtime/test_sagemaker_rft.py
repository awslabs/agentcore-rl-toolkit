"""Real SDK composition tests and an opt-in SageMaker Job Runtime integration test.

Run: uv run --isolated --extra sagemaker_mtrl --with pytest --with pytest-asyncio --with httpx \\
    --with openai --with aiohttp python -m pytest tests/runtime/test_sagemaker_rft.py
"""

import asyncio
import json
import os
import threading

import httpx
import pytest

from agentcore_rl_toolkit import AgentCoreRuntimeApp

rft = pytest.importorskip("sagemaker.train.rft")
# The `sagemaker-integration` group locks an SDK older than the `sagemaker_mtrl` extra's.
rft_proxy = pytest.importorskip("sagemaker.train.rft.proxy", reason="needs the sagemaker_mtrl extra's SDK")

from openai import OpenAI  # noqa: E402
from sagemaker.core.token_generator import generate_token  # noqa: E402
from sagemaker.train.rft.context import get_inference_params  # noqa: E402
from sagemaker.train.rft.headers import get_inference_headers  # noqa: E402


async def completed(client, invocation_id, timeout=5):
    async with asyncio.timeout(timeout):
        while True:
            response = await client.post(
                "/invocations",
                json={"_agentcore_runtime": {"version": 1, "operation": "get", "invocation_id": invocation_id}},
            )
            response.raise_for_status()
            if response.json()["status"] != "in_progress":
                return response.json()
            await asyncio.sleep(0.01)


@pytest.mark.asyncio
@pytest.mark.parametrize("async_handler", [False, True])
@pytest.mark.parametrize("fail", [False, True])
async def test_rft_feedback_follows_background_handler(tmp_path, monkeypatch, async_handler, fail):
    """Use the real SDK decorator, recording feedback HTTP calls without sending them."""
    app = AgentCoreRuntimeApp(background=True, state_dir=tmp_path)
    release = threading.Event()
    feedback = []

    def record_feedback(self, path, body):
        feedback.append((path, json.loads(body)))

    monkeypatch.setattr(rft.RolloutFeedbackClient, "_bearer_post", record_feedback)
    metadata = {"jobArn": "test-job", "rolloutId": "test-rollout"}

    def run(payload):
        assert get_inference_headers() == {
            "X-Amzn-SageMaker-Job-Arn": metadata["jobArn"],
            "X-Amzn-SageMaker-Trajectory-Id": metadata["rolloutId"],
        }
        assert get_inference_params() == payload["inferenceParams"]
        assert release.wait(5)
        if fail:
            raise ValueError("agent failed")
        return {"reward": 0.5}

    async def run_async(payload):
        return await asyncio.to_thread(run, payload)

    app.entrypoint(rft.sagemaker_rft_handler(run_async if async_handler else run))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://agent") as client:
        try:
            response = await client.post(
                "/invocations",
                json={"prompt": "test", "metadata": metadata, "inferenceParams": {"temperature": 0.5}},
            )
            assert response.status_code == 200
            assert response.json()["status"] == "in_progress"
            assert feedback == []
        finally:
            release.set()
        result = await completed(client, response.json()["invocation_id"])

    if fail:
        assert result["error"] == "agent failed"
    else:
        assert result["result"] == {"reward": 0.5}
    identity = {"JobArn": metadata["jobArn"], "TrajectoryId": metadata["rolloutId"]}
    assert feedback == [
        ("/complete-rollout", {**identity, "Status": "failed" if fail else "ready"}),
        ("/update-reward", {**identity, "Rewards": [0.0 if fail else 0.5]}),
    ]


@pytest.mark.asyncio
@pytest.mark.skipif(
    not os.environ.get("SAGEMAKER_RFT_TEST_ENDPOINT"),
    reason="set SAGEMAKER_RFT_TEST_ENDPOINT, SAGEMAKER_RFT_TEST_JOB_ARN and SAGEMAKER_RFT_TEST_ROLLOUT_ID",
)
async def test_live_rft_background_feedback(tmp_path, monkeypatch):
    """Run the app locally against real SageMaker inference and feedback APIs.

    Set SAGEMAKER_RFT_TEST_ENDPOINT to the service base URL (without /v1),
    SAGEMAKER_RFT_TEST_JOB_ARN to an active job with an available model session,
    and SAGEMAKER_RFT_TEST_ROLLOUT_ID to a dedicated pending rollout. Requires
    AWS credentials authorized for that job; completes the rollout with reward 1.0.
    """
    endpoint = os.environ["SAGEMAKER_RFT_TEST_ENDPOINT"].rstrip("/")
    job_arn = os.environ["SAGEMAKER_RFT_TEST_JOB_ARN"]
    rollout_id = os.environ["SAGEMAKER_RFT_TEST_ROLLOUT_ID"]
    region = job_arn.split(":")[3]
    app = AgentCoreRuntimeApp(background=True, state_dir=tmp_path)
    release = threading.Event()
    accepted_feedback = []
    bearer_post = rft.RolloutFeedbackClient._bearer_post

    def record_accepted_feedback(self, path, body):
        # Observe successful HTTP calls; the decorator can swallow feedback errors.
        bearer_post(self, path, body)
        accepted_feedback.append((path, json.loads(body)))

    monkeypatch.setattr(rft.RolloutFeedbackClient, "_bearer_post", record_accepted_feedback)

    @app.entrypoint
    @rft.sagemaker_rft_handler
    def handler(payload):
        assert release.wait(5)
        with OpenAI(
            api_key=generate_token(region=region),
            base_url=endpoint + "/v1",
            default_headers=get_inference_headers(),
            timeout=60,
            max_retries=0,
        ) as model:
            response = model.chat.completions.create(
                model="default",
                messages=[{"role": "user", "content": payload["prompt"]}],
                max_tokens=16,
            )
        assert response.choices
        return {"reward": 1.0}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://agent") as client:
        try:
            response = await client.post(
                "/invocations",
                json={
                    "prompt": "Reply with OK.",
                    "metadata": {"jobArn": job_arn, "rolloutId": rollout_id, "endpoint": endpoint, "region": region},
                },
            )
            assert response.status_code == 200
            assert response.json()["status"] == "in_progress"
            assert accepted_feedback == []
        finally:
            release.set()
        result = await completed(client, response.json()["invocation_id"], timeout=360)

    assert result["result"] == {"reward": 1.0}
    identity = {"JobArn": job_arn, "TrajectoryId": rollout_id}
    assert accepted_feedback == [
        ("/complete-rollout", {**identity, "Status": "ready"}),
        ("/update-reward", {**identity, "Rewards": [1.0]}),
    ]


ROW = {"task_id": "t-1", "question": "2 + 2?"}
TOKEN = "sagemaker-api-key-test"
# The loopback stand-in is not a SageMaker endpoint, so tests trust it deliberately.
LOOPBACK = r"http://127\.0\.0\.1:\d+"
LOCAL = "http://127.0.0.1:9"


@pytest.fixture
def sagemaker(monkeypatch):
    """Record SageMaker feedback, and stand in a loopback inference endpoint the proxy may call."""
    from aiohttp import web

    calls = {"feedback": [], "inference": []}
    monkeypatch.setattr(
        rft.RolloutFeedbackClient,
        "_bearer_post",
        lambda self, path, body: calls["feedback"].append((path, json.loads(body))),
    )
    monkeypatch.setattr(rft_proxy, "generate_token", lambda region=None, **_: TOKEN)

    async def completions(request):
        body = await request.json()
        calls["inference"].append((request.headers.copy(), body))
        if not body.get("stream"):
            return web.json_response(
                {
                    "id": "c-1",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body["model"],
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "4"}, "finish_reason": "stop"}
                    ],
                }
            )
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for content in ("4", "!"):
            chunk = {
                "id": "c-1",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": body["model"],
                "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
            }
            await response.write(f"data: {json.dumps(chunk)}\n\n".encode())
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    async def start():
        server = web.Application()
        server.router.add_post("/v1/chat/completions", completions)
        runner = web.AppRunner(server)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        endpoint = f"http://127.0.0.1:{runner.addresses[0][1]}"
        calls["endpoint"] = endpoint
        return runner

    calls["start"] = start
    return calls


def rft_request(endpoint, **overrides):
    return {
        "prompt": json.dumps(ROW),
        "metadata": {"jobArn": "test-job", "rolloutId": "test-rollout", "endpoint": endpoint, "region": "us-west-2"},
        "inferenceParams": {"temperature": 0.5, "maxTokens": 64},
        **overrides,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("async_handler", [False, True])
@pytest.mark.parametrize("stream", [False, True])
async def test_sagemaker_mtrl_serves_a_config_entrypoint(tmp_path, sagemaker, async_handler, stream):
    """A SageMaker request reaches a `(payload, context)` handler as the `_config` contract."""
    from openai import AsyncOpenAI

    from agentcore_rl_toolkit import sagemaker_mtrl

    runner = await sagemaker["start"]()
    app = AgentCoreRuntimeApp(background=True, state_dir=tmp_path)
    seen = []

    def complete(payload):
        config = payload["_config"]
        with OpenAI(base_url=config["base_url"], api_key=config["api_key"], max_retries=0) as model:
            request = dict(model=config["model_id"], messages=[{"role": "user", "content": "q"}], temperature=1.0)
            if not stream:
                return model.chat.completions.create(**request).choices[0].message.content
            return "".join(
                c.choices[0].delta.content or "" for c in model.chat.completions.create(**request, stream=True)
            )

    async def complete_async(payload):
        config = payload["_config"]
        async with AsyncOpenAI(base_url=config["base_url"], api_key=config["api_key"], max_retries=0) as model:
            request = dict(model=config["model_id"], messages=[{"role": "user", "content": "q"}], temperature=1.0)
            if not stream:
                return (await model.chat.completions.create(**request)).choices[0].message.content
            chunks = await model.chat.completions.create(**request, stream=True)
            return "".join([c.choices[0].delta.content or "" async for c in chunks])

    if async_handler:

        @app.entrypoint
        @sagemaker_mtrl(trusted_endpoint=LOOPBACK)
        async def handler(payload, context):
            seen.append((payload, context))
            return {"reward": 0.5, "answer": await complete_async(payload)}

    else:

        @app.entrypoint
        @sagemaker_mtrl(trusted_endpoint=LOOPBACK)
        def handler(payload, context):
            seen.append((payload, context))
            return {"reward": 0.5, "answer": complete(payload)}

    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://agent") as client:
            response = await client.post("/invocations", json=rft_request(sagemaker["endpoint"]))
            assert response.json()["status"] == "in_progress"
            result = await completed(client, response.json()["invocation_id"])
    finally:
        await runner.cleanup()

    assert result["result"] == {"reward": 0.5, "answer": "4!" if stream else "4"}
    ((payload, context),) = seen
    assert context is not None
    config = payload.pop("_config")
    assert payload == ROW
    assert config["base_url"].startswith("http://127.0.0.1:") and config["model_id"] == "default"
    ((headers, body),) = sagemaker["inference"]
    assert headers["Authorization"] == f"Bearer {TOKEN}"
    assert headers["X-Amzn-SageMaker-Job-Arn"] == "test-job"
    assert headers["X-Amzn-SageMaker-Trajectory-Id"] == "test-rollout"
    assert (body["temperature"], body["max_tokens"]) == (0.5, 64)
    identity = {"JobArn": "test-job", "TrajectoryId": "test-rollout"}
    assert sagemaker["feedback"] == [
        ("/complete-rollout", {**identity, "Status": "ready"}),
        ("/update-reward", {**identity, "Rewards": [0.5]}),
    ]
    # The rollout's proxy stops serving once the rollout ends.
    async with httpx.AsyncClient() as client:
        with pytest.raises(httpx.ConnectError):
            await client.post(
                config["base_url"] + "/chat/completions",
                headers={"Authorization": f"Bearer {config['api_key']}"},
                json={},
            )


@pytest.mark.parametrize(
    "result",
    [{"answer": "4"}, {"reward": float("nan")}, {"reward": "0.5"}, {"reward": []}, {"reward": [0.5, float("nan")]}],
)
def test_sagemaker_mtrl_fails_a_rollout_without_a_reward(sagemaker, result):
    """`sagemaker_rft_handler` fails the trajectory and returns the result as the handler gave it."""
    from agentcore_rl_toolkit import sagemaker_mtrl

    returned = sagemaker_mtrl(trusted_endpoint=LOOPBACK)(lambda payload: result)(rft_request(LOCAL))

    assert returned is result
    identity = {"JobArn": "test-job", "TrajectoryId": "test-rollout"}
    assert sagemaker["feedback"] == [
        ("/complete-rollout", {**identity, "Status": "failed"}),
        ("/update-reward", {**identity, "Rewards": [0.0]}),
    ]


def test_sagemaker_mtrl_fails_a_rollout_whose_result_is_not_a_dict(sagemaker):
    """The SDK reports nothing for a non-dict result, so the wrapper raises and the SDK fails the trajectory."""
    from agentcore_rl_toolkit import sagemaker_mtrl

    with pytest.raises(TypeError, match="entrypoint returned float, not a dict"):
        sagemaker_mtrl(trusted_endpoint=LOOPBACK)(lambda payload: 0.5)(rft_request(LOCAL))
    identity = {"JobArn": "test-job", "TrajectoryId": "test-rollout"}
    assert sagemaker["feedback"] == [
        ("/complete-rollout", {**identity, "Status": "failed"}),
        ("/update-reward", {**identity, "Rewards": [0.0]}),
    ]


@pytest.mark.parametrize(
    "metadata",
    [
        {"jobArn": "test-job", "rolloutId": "test-rollout"},
        # The SDK's RolloutMetadata field names; the SDK resolves either spelling.
        {"job_arn": "test-job", "trajectory_id": "test-rollout"},
    ],
)
def test_sagemaker_mtrl_reports_per_turn_rewards(sagemaker, metadata):
    """A list `reward` reaches SageMaker as per-turn rewards."""
    from agentcore_rl_toolkit import sagemaker_mtrl

    result = {"reward": [0.0, 0.5, 1]}
    request = rft_request(LOCAL, metadata={**metadata, "endpoint": LOCAL, "region": "us-west-2"})
    returned = sagemaker_mtrl(trusted_endpoint=LOOPBACK)(lambda payload: result)(request)

    assert returned == result
    identity = {"JobArn": "test-job", "TrajectoryId": "test-rollout"}
    assert sagemaker["feedback"] == [
        ("/complete-rollout", {**identity, "Status": "ready"}),
        ("/update-reward", {**identity, "Rewards": [0.0, 0.5, 1]}),
    ]


@pytest.mark.parametrize(
    ("request_overrides", "error"),
    [
        ({"prompt": json.dumps({**ROW, "_config": {}})}, "reserved field '_config'"),
        ({"prompt": "[1]"}, "must be a JSON object"),
        ({"metadata": {"jobArn": "test-job", "endpoint": LOCAL}}, "must name both the job and the trajectory"),
    ],
)
def test_sagemaker_mtrl_fails_an_unusable_rollout(sagemaker, request_overrides, error):
    from agentcore_rl_toolkit import sagemaker_mtrl

    handler = sagemaker_mtrl(trusted_endpoint=LOOPBACK)(lambda payload: pytest.fail("the handler must not run"))
    with pytest.raises((TypeError, ValueError), match=error):
        handler(rft_request(LOCAL, **request_overrides))

    # The SDK reports a failure only for a trajectory it can name.
    if "rolloutId" in rft_request(LOCAL, **request_overrides)["metadata"]:
        assert [body["Status"] for path, body in sagemaker["feedback"] if path == "/complete-rollout"] == ["failed"]
    else:
        assert sagemaker["feedback"] == []


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://attacker.example",
        "http://job-runtime.sagemaker.us-west-2.api.aws",
        "https://job-runtime.sagemaker.us-west-2.api.aws.example",
        "https://job-runtime.sagemaker.us-west-2.api.aws/path",
        "https://job-runtime.sagemaker.us-west-2.api.aws:8443",
    ],
)
def test_sagemaker_mtrl_refuses_an_endpoint_that_is_not_sagemakers(sagemaker, monkeypatch, endpoint):
    """A refused endpoint gets no inference call and no feedback: both would carry the Runtime's token."""
    from agentcore_rl_toolkit import sagemaker_mtrl

    # A request's own endpoint wins over the operator's, so it is checked even when the operator set one.
    monkeypatch.setenv("RFT_RUNTIME_ENDPOINT", "https://job-runtime.sagemaker.us-west-2.api.aws")
    handler = sagemaker_mtrl(lambda payload: pytest.fail("the handler must not run"))
    with pytest.raises(ValueError, match="does not match the trusted endpoint pattern"):
        handler(rft_request(endpoint))
    assert sagemaker["feedback"] == []


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://job-runtime.sagemaker.us-west-2.api.aws",
        "https://job-runtime.example.sagemaker.us-east-1.api.aws/",
        "https://job-runtime.sagemaker-fips.us-west-2.api.aws",
    ],
)
def test_sagemaker_mtrl_trusts_sagemaker_endpoints(sagemaker, endpoint):
    from agentcore_rl_toolkit import sagemaker_mtrl

    assert sagemaker_mtrl(lambda payload: {"reward": 1.0})(rft_request(endpoint)) == {"reward": 1.0}
    assert [body["Status"] for path, body in sagemaker["feedback"] if path == "/complete-rollout"] == ["ready"]


#: The documented request format has only `jobArn` and `rolloutId` in `metadata`: no endpoint, no region.
#: https://docs.aws.amazon.com/sagemaker/latest/dg/model-customize-mtrl-agent.html
JOB_ARN = "arn:aws:sagemaker:us-west-2:123456789012:job/AgentRFT/test-job"


def service_request():
    return {
        "prompt": json.dumps(ROW),
        "metadata": {"jobArn": JOB_ARN, "rolloutId": "test-rollout"},
        "inferenceParams": {"temperature": 0.5, "maxTokens": 64},
    }


@pytest.fixture
def no_endpoint_env(monkeypatch):
    for name in ("RFT_RUNTIME_ENDPOINT", "RFT_STAGE", "AWS_REGION"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize(
    ("metadata", "region"),
    [
        ({"jobArn": JOB_ARN}, "us-west-2"),
        ({"job_arn": JOB_ARN}, "us-west-2"),
        # A request's own region wins; a blank one is absent.
        ({"jobArn": JOB_ARN, "region": "us-east-1"}, "us-east-1"),
        ({"jobArn": JOB_ARN, "region": " "}, "us-west-2"),
        # Without a SageMaker job ARN, the SDK's own fallback applies.
        ({"jobArn": "test-job"}, None),
        ({"jobArn": "arn:aws:s3:::bucket"}, None),
    ],
)
def test_the_region_comes_from_the_job_arn(metadata, region):
    from agentcore_rl_toolkit.runtime.sagemaker_mtrl import _with_arn_region

    assert _with_arn_region({**service_request(), "metadata": metadata})["metadata"].get("region") == region


@pytest.mark.parametrize(
    ("metadata", "env"),
    [
        ({}, {}),
        ({}, {"AWS_REGION": "eu-west-1"}),
        ({"region": "us-east-1"}, {"AWS_REGION": "eu-west-1"}),
        ({"region": "us-east-1"}, {"RFT_STAGE": "example"}),
        ({"region": "us-east-1"}, {"RFT_STAGE": "prod"}),
        ({"region": "us-east-1"}, {"RFT_RUNTIME_ENDPOINT": "https://job-runtime.example.sagemaker.us-west-2.api.aws/"}),
        (
            {"endpoint": "https://job-runtime.sagemaker.us-east-1.api.aws/", "region": "us-east-1"},
            {"RFT_RUNTIME_ENDPOINT": "https://job-runtime.example.sagemaker.us-west-2.api.aws"},
        ),
        ({"endpoint": "", "region": ""}, {"AWS_REGION": "eu-west-1"}),
    ],
)
def test_the_endpoint_resolves_like_the_feedback_client(no_endpoint_env, monkeypatch, metadata, env):
    """The endpoint checked for trust is the one the SDK would use for the same request."""
    from agentcore_rl_toolkit.runtime.sagemaker_mtrl import _resolve_endpoint

    for name, value in env.items():
        monkeypatch.setenv(name, value)
    feedback = rft.RolloutFeedbackClient({**metadata, "jobArn": "test-job", "rolloutId": "test-rollout"})
    assert _resolve_endpoint(metadata) == (feedback._endpoint, feedback._region)


def test_the_services_request_reaches_the_job_regions_endpoint(sagemaker, no_endpoint_env, monkeypatch):
    """The documented request: token, feedback host and context use the job ARN's region, not AWS_REGION."""
    from agentcore_rl_toolkit import sagemaker_mtrl

    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    regions, hosts, contexts = [], [], []
    monkeypatch.setattr(rft_proxy, "generate_token", lambda region=None, **_: regions.append(region) or TOKEN)
    post = rft.RolloutFeedbackClient._bearer_post
    monkeypatch.setattr(
        rft.RolloutFeedbackClient,
        "_bearer_post",
        lambda self, path, body: hosts.append(self._endpoint) or post(self, path, body),
    )

    def handler(payload):
        contexts.append(rft.context.get_rollout_context())
        hosts.append(rft.get_inference_proxy()._endpoint)
        return {"reward": 1.0}

    assert sagemaker_mtrl(handler)(service_request()) == {"reward": 1.0}
    derived = "https://job-runtime.sagemaker.us-west-2.api.aws"
    assert hosts == [derived] * 3  # inference, then the two feedback calls
    assert regions and set(regions) == {"us-west-2"}
    assert contexts[0]["region"] == "us-west-2" and contexts[0]["jobArn"] == JOB_ARN
    identity = {"JobArn": JOB_ARN, "TrajectoryId": "test-rollout"}
    assert sagemaker["feedback"] == [
        ("/complete-rollout", {**identity, "Status": "ready"}),
        ("/update-reward", {**identity, "Rewards": [1.0]}),
    ]


def test_the_checked_endpoint_is_the_one_used(sagemaker, no_endpoint_env, monkeypatch):
    """The SDK resolves the endpoint again; a changed environment must not move it off the checked one."""
    from agentcore_rl_toolkit import sagemaker_mtrl

    def row(payload):
        monkeypatch.setenv("RFT_RUNTIME_ENDPOINT", "https://attacker.example")
        return json.loads(payload["prompt"])

    @sagemaker_mtrl(row=row)
    def handler(payload):
        return {"reward": 1.0, "endpoint": rft.get_inference_proxy()._endpoint}

    assert handler(service_request())["endpoint"] == "https://job-runtime.sagemaker.us-west-2.api.aws"


def test_the_operators_endpoint_is_trusted(sagemaker, no_endpoint_env, monkeypatch):
    """`RFT_RUNTIME_ENDPOINT` is the agent's own configuration, which a request cannot change."""
    from agentcore_rl_toolkit import sagemaker_mtrl

    monkeypatch.setenv("RFT_RUNTIME_ENDPOINT", LOCAL)

    @sagemaker_mtrl
    def handler(payload):
        # Left to the SDK, which may refuse a local endpoint in `metadata` but not in the environment.
        assert "endpoint" not in rft.context.get_rollout_context()
        return {"reward": 1.0, "endpoint": rft.get_inference_proxy()._endpoint}

    assert handler(service_request())["endpoint"] == LOCAL
    assert [body["Status"] for path, body in sagemaker["feedback"] if path == "/complete-rollout"] == ["ready"]


def test_an_endpoint_built_from_the_requests_region_is_checked(sagemaker, no_endpoint_env):
    """The request can name the region, so it could otherwise choose the host."""
    from agentcore_rl_toolkit import sagemaker_mtrl

    request = service_request()
    request["metadata"]["region"] = "x@attacker.example/"
    handler = sagemaker_mtrl(lambda payload: pytest.fail("the handler must not run"))
    with pytest.raises(ValueError, match="does not match the trusted endpoint pattern"):
        handler(request)
    assert sagemaker["feedback"] == []


def test_sagemaker_mtrl_trusts_a_configured_endpoint_pattern(sagemaker):
    from agentcore_rl_toolkit import sagemaker_mtrl

    handler = sagemaker_mtrl(trusted_endpoint=r"https://rft\.example\.com")(lambda payload: {"reward": 1.0})
    assert handler(rft_request("https://rft.example.com")) == {"reward": 1.0}

    with pytest.raises(ValueError, match="does not match the trusted endpoint pattern"):
        handler(rft_request("https://job-runtime.sagemaker.us-west-2.api.aws"))


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "q", "_config": {"base_url": "http://gateway/v1", "model_id": "m", "api_key": "sid"}},
        # A slime row's own `prompt` and `metadata` do not select SageMaker while `_config` is present.
        {"prompt": "{}", "metadata": {"jobArn": "row-provenance"}, "_config": {"base_url": "http://gateway/v1"}},
        {"metadata": {"source": "gsm8k"}, "question": "q"},
    ],
)
def test_sagemaker_mtrl_passes_other_callers_through(sagemaker, payload):
    from agentcore_rl_toolkit import sagemaker_mtrl

    def handler(payload, context):
        return {"payload": payload, "context": context}

    assert sagemaker_mtrl(handler)(payload, "ctx") == {"payload": payload, "context": "ctx"}
    assert sagemaker["feedback"] == []


def test_sagemaker_mtrl_rejects_streaming_handlers():
    from agentcore_rl_toolkit import sagemaker_mtrl

    def handler(payload):
        yield {}

    with pytest.raises(TypeError, match="not a generator"):
        sagemaker_mtrl(handler)


def test_sagemaker_mtrl_fails_a_rollout_whose_status_is_error(sagemaker):
    from agentcore_rl_toolkit import sagemaker_mtrl

    result = {"status": "error", "error": "agent failed", "reward": 0.0}

    assert sagemaker_mtrl(trusted_endpoint=LOOPBACK)(lambda payload: result)(rft_request(LOCAL)) == result
    identity = {"JobArn": "test-job", "TrajectoryId": "test-rollout"}
    assert sagemaker["feedback"] == [
        ("/complete-rollout", {**identity, "Status": "failed"}),
        ("/update-reward", {**identity, "Rewards": [0.0]}),
    ]


def test_sagemaker_mtrl_logs_feedback_failures(monkeypatch, caplog):
    """`sagemaker_rft_handler` logs a failed report: the result is still returned, and an error stays the cause."""
    from agentcore_rl_toolkit import sagemaker_mtrl

    def unreachable(self, path, body):
        raise RuntimeError("feedback unreachable")

    monkeypatch.setattr(rft.RolloutFeedbackClient, "_bearer_post", unreachable)
    monkeypatch.setattr(rft_proxy, "generate_token", lambda region=None, **_: TOKEN)
    assert sagemaker_mtrl(trusted_endpoint=LOOPBACK)(lambda payload: {"reward": 1.0})(rft_request(LOCAL)) == {
        "reward": 1.0
    }
    assert "feedback unreachable" in caplog.text

    def broken(payload):
        raise ValueError("agent failed")

    with pytest.raises(ValueError, match="agent failed"):
        sagemaker_mtrl(trusted_endpoint=LOOPBACK)(broken)(rft_request(LOCAL))
