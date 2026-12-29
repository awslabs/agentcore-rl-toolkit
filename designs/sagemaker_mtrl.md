# SageMaker MTRL: one entrypoint for ART backends and SageMaker RFT

| Field | Value |
| --- | --- |
| Status | Proposed |
| Implementation | In progress |
| Date | 2026-10-29 |

## Summary

`@sagemaker_mtrl` lets one `AgentCoreRuntimeApp` entrypoint, written for ART's
`_config` contract, serve both ART's training backends (slime, verl, Tinker)
and SageMaker RFT's multi-turn RL (MTRL) rollouts. ART translates the request
and adds inference authentication, trajectory headers, and sampling
parameters through the SDK's inference proxy; the SDK's `sagemaker_rft_handler`
reports completion and reward.
An agent adds one decorator and no SageMaker code:

```python
from agentcore_rl_toolkit import AgentCoreRuntimeApp, sagemaker_mtrl

app = AgentCoreRuntimeApp(background=True)  # respond at once; the rollout runs in the background

@app.entrypoint
@sagemaker_mtrl
def invoke_agent(payload, context):
    config = payload["_config"]  # base_url, model_id, api_key, whichever trainer called
    result = run_agent(payload, config)
    return {"reward": compute_reward(result)}
```

SageMaker reads the outcome from its feedback APIs, not from the response, so
rollouts work in the foreground or background. `background=True` keeps a long
rollout from depending on an open connection; it applies to requests without a
protocol envelope.

## Problem

The two callers use incompatible contracts.

| | ART backends | SageMaker RFT |
| --- | --- | --- |
| Request | `{**task, "_config": {base_url, model_id, api_key}}` | `{"prompt": <row JSON string>, "metadata": {jobArn, rolloutId}, "inferenceParams": {...}}` |
| Inference | `_config.base_url`; `api_key` is the gateway session ID | `<endpoint>/v1` with a SageMaker bearer token and `X-Amzn-SageMaker-Job-Arn` / `X-Amzn-SageMaker-Trajectory-Id` on every call |
| Sampling | Owned by the trainer | `inferenceParams` (`temperature`, `topP`, `maxTokens`) |
| Outcome | The trainer reads `reward` from the result | The agent calls `/complete-rollout` and `/update-reward` |

The SageMaker SDK's `sagemaker_rft_handler` reports the outcome and, from
`sagemaker-train` 1.30.0, forwards `context` and fails a trajectory without a
valid reward. It does not translate the request or authenticate inference, so
an agent written for `_config` cannot run a SageMaker request without
SageMaker-specific code.

## Contract

The wrapper selects a path per request:

| Request | Path |
| --- | --- |
| Carries `_config` | The handler receives the payload unchanged and nothing is reported to SageMaker. |
| No `_config`, a string `prompt` and an object `metadata` | Translated and reported, as below. |
| Neither | The handler receives the payload unchanged. |

`_config` is checked first, so a dataset row's own `metadata` cannot select the
SageMaker path for an ART backend request.

SageMaker's request carries `prompt`, `metadata`, and optionally
`inferenceParams` (`temperature`, `topP`, `maxTokens`). The
[documented request format](https://docs.aws.amazon.com/sagemaker/latest/dg/model-customize-mtrl-agent.html)
has only `jobArn` and `rolloutId` in `metadata`, so ART derives the endpoint and region
(see [Endpoint trust](#endpoint-trust)); `endpoint` and `region` are honored when
present. The SDK reads the job and trajectory in whichever spellings it accepts.
A request whose endpoint cannot be determined, or whose job or trajectory the
SDK cannot name, is refused.

On the SageMaker path the handler receives
`{**row, "_config": {"base_url", "model_id", "api_key"}}`, where `row` is
`json.loads(payload["prompt"])`. SageMaker's `metadata` and `inferenceParams`
are withheld, so they cannot collide with fields of the row. A row that is not
an object or contains `_config` is refused.

The handler keeps its signature, including `context`, and may be synchronous or
`async`. Generator handlers are refused at decoration time because the outcome
is reported from a returned dict.

`sagemaker_rft_handler` reports the outcome by its own rules:

| Handler outcome | Reported to SageMaker | Returned to the app |
| --- | --- | --- |
| Dict with `status: "error"` | `failed`, reward 0 | The result |
| Dict with `status: "skipped"` | Nothing | The result |
| Dict whose `reward` is a finite number | `ready`, then `[reward]` | The result |
| Dict whose `reward` is a non-empty list of finite numbers | `ready`, then the list | The result |
| Dict with any other `reward` (missing, `NaN`, non-numeric, empty) | `failed`, reward 0 | The result |
| Non-dict result, or an exception | `failed`, reward 0 | The exception, persisted as `error` |

The SDK reports nothing for a non-dict result, so the wrapper raises
`TypeError` for one, and the SDK fails the trajectory. A feedback call that
fails is logged by the SDK; the record keeps the handler's result or error.

A list `reward` reports per-turn rewards to SageMaker, but ART's backends
reject it, so a handler serving both callers returns a scalar `reward`.

Options:

- `row=`: `payload -> row` for datasets that encode `prompt` differently.
- `trusted_endpoint=`: the regular expression an endpoint taken or built from
  the request must match (see [Endpoint trust](#endpoint-trust)).

## Design decisions

### Loopback inference proxy

SageMaker inference needs a bearer token and two trajectory headers on every
call. `_config` carries neither headers nor a refreshable credential, and the
agent's model client is built from `_config` alone. On the SageMaker path,
`_config.base_url` and `api_key` are those of the SDK's `get_inference_proxy()`,
a loopback proxy per rollout that forwards `/v1/*` to `<endpoint>/v1/*`. It adds
the token and headers, applies `inferenceParams`, and streams responses.

The proxy keeps the agent free of SageMaker code, and the token never enters
the payload, the result, or the invocation record. The wrapper starts it before
the handler runs, so a token that cannot be generated fails the rollout there
rather than on the first model call. `sagemaker_rft_handler` closes it when the
handler returns.

Extending `_config` with a `headers` field would avoid the proxy but requires
every agent to forward the headers to its client, and leaves a fixed token in
the payload for the whole episode. The SDK's framework adapters (`wrap_model`)
inject the headers, but only for the frameworks they cover.

### Reporting through `sagemaker_rft_handler`

On the SageMaker path, the wrapper calls the handler through the SDK's
`sagemaker_rft_handler`, which sets and clears the SDK's rollout context and
reports the outcome. Agents that read the context, for example through the
SDK's framework adapters, keep working, and SageMaker's success and failure
rules stay with the SDK rather than being reimplemented in ART. The SDK
decorator forwards `context` and validates rewards from `sagemaker-train`
1.30.0.

The SDK decorator receives SageMaker's request, with the checked endpoint and
region added to `metadata`, and creates its feedback client from it before the
handler runs. The wrapper therefore checks the endpoint before calling it (see
[Endpoint trust](#endpoint-trust)), and translates the request and routes
inference inside it, so a failure there is reported.

### Token refresh

SageMaker rejects a token about 15 minutes after it is signed. The SDK's proxy
regenerates it every 5 minutes, and once more when a request is answered with
`401` or `403`, so episodes may outlast one token.

### Sampling parameters

The proxy sets `inferenceParams` on completions requests, overriding the
agent's values, so rollouts sample with the settings SageMaker trains with.
`maxTokens` sets `max_completion_tokens` when the request uses that field and
`max_tokens` otherwise.

### Endpoint trust

One endpoint, SageMaker's RFT Runtime Service, serves both inference
(`<endpoint>/v1/*`) and feedback (`/complete-rollout`, `/update-reward`). The
wrapper resolves it as the SDK does: `metadata.endpoint`, else
`RFT_RUNTIME_ENDPOINT`, else the endpoint built from the region and `RFT_STAGE`.

The documented request format has no `metadata.region`, and without it the SDK
takes the region from `AWS_REGION`, else `us-west-2`. SageMaker requires the
Runtime and the job to be in the same region, but the agent's image may set
`AWS_REGION` to another one, as an image that fixes it to `us-west-2` does when
deployed in `us-east-1`. The wrapper therefore sets `metadata.region` from the
job ARN when the request names no region, in the request the SDK's decorator
receives, so inference, the token, and feedback use the job's region.

The endpoint may come from caller-supplied `metadata`, and both inference and
feedback carry a token signed with the Runtime's credentials. The wrapper
refuses an endpoint taken from `metadata` or built from the region, before
anything is reported, unless it fully matches `TRUSTED_ENDPOINT`,
`https://job-runtime[.<stage>].sagemaker[-fips].<region>.api.aws`, or another
pattern passed as `trusted_endpoint=`. `RFT_RUNTIME_ENDPOINT` is trusted as
given: the agent's operator sets it, and a request cannot change it. A
`metadata.endpoint` takes precedence over it and is still checked.

The wrapper sets the region and the checked endpoint in the request's
`metadata`, which the SDK reads before its fallbacks, so its proxy and feedback
client use exactly these. It leaves `RFT_RUNTIME_ENDPOINT` for the SDK to read,
since #6637 would reject a local endpoint in `metadata`. A refused request reaches neither the endpoint nor the feedback
APIs, so the trajectory's outcome is not reported.

The SDK's proxy and feedback client do not check the endpoint.
[aws/sagemaker-python-sdk#6637](https://github.com/aws/sagemaker-python-sdk/pull/6637)
proposes that check; once a release includes it, the wrapper's can be removed.

### Handler wrapper, not an app option

`AgentCoreRuntimeApp` treats payloads and results as opaque, and its protocol
envelope is the only field it removes. Translation is therefore a choice made by
the decorated handler. The wrapper composes with the app's foreground and
background execution, protocol envelopes, and invocation records unchanged.

### Dependencies

Install the extra in the agent's image. It includes `[server]`:

```bash
uv pip install "agentcore-rl-toolkit[sagemaker_mtrl]"
```

The SageMaker SDK is in the `sagemaker_mtrl` extra and imported only when a
SageMaker request arrives, so images serving only ART backends do not need it.

### SDK coupling

All SageMaker knowledge is in `_MtrlAdapter` and `_MtrlRollout`; the handler
wrapper is protocol-independent. ART implements the request shape (`prompt`, the
job ARN's region) and endpoint trust, for which the SDK has no public API:

| ART | SDK behavior |
| --- | --- |
| `_resolve_endpoint` | The endpoint and region the SDK resolves from `metadata` |
| `TRUSTED_ENDPOINT` | The hosts the SDK resolves to; ART defines the pattern, since the SDK has none |

The SDK does the rest through public functions:

| SDK function | Used for |
| --- | --- |
| `sagemaker_rft_handler` | The SDK's rollout context, and the outcome reported from the handler's result |
| `get_inference_proxy` | The proxy `_config` addresses: token, trajectory headers, sampling parameters, streaming |
| `make_inference_headers` | Whether `metadata`, in any spelling the SDK accepts, names the job and trajectory |

The `sagemaker_mtrl` extra requires `sagemaker-train` 1.34.0, the first release
with `get_inference_proxy`, and bounds it to the tested major version. That needs `boto3` 1.45, which `aiobotocore` in the `rollout` extra does not
allow yet, so the two extras cannot be installed together.
`tests/runtime/test_sagemaker_rft.py` checks `_resolve_endpoint` against the
installed SDK's feedback client, so a change there fails the tests before the
bound is raised.

## Security

- The proxy binds `127.0.0.1` on an ephemeral port and is reachable only inside
  the Runtime session's microVM, the access boundary.
- Requests without the proxy's key receive `401` and are not forwarded; once
  the rollout ends, the proxy no longer accepts connections.
- The SageMaker token is held by the proxy and is never returned to the
  handler.
- Endpoint trust is enforced as described above.

## Limitations

- Per-turn rewards reach SageMaker only from a list `reward`, which ART's
  backends reject, so one handler cannot report per-turn rewards to SageMaker
  and a scalar to ART's backends.
- A failed trajectory reports reward 0. The SDK's partial reward on failure is
  not used.
- A background request without a protocol envelope gets a new invocation ID,
  so a retried SageMaker request may run again. The feedback client skips
  calls for trajectories SageMaker reports as already processed.

## Validation

`tests/runtime/test_sagemaker_rft.py` runs the real `sagemaker_rft_handler` and
feedback client against a loopback stand-in for the SageMaker endpoint, with
feedback calls recorded.
It covers synchronous and `async` handlers with `context` in background
execution, streaming and non-streaming completions, the token, headers, and
sampling parameters received upstream, the proxy stopping after the rollout,
failed-reward cases, non-dict results, per-turn rewards, snake_case and
camelCase metadata, `status: "error"`, logged feedback failures, unusable rows and
metadata, refused, trusted, and configured endpoints, and pass-through of ART
backend payloads, the job ARN's region taking precedence over `AWS_REGION`, the SDK using the
endpoint that was checked, `RFT_RUNTIME_ENDPOINT` being trusted without
overriding the check on a request's endpoint or region, and `_resolve_endpoint`'s parity with the installed
SDK. A live test against a SageMaker job is pending.

## Changes

| File | Change |
| --- | --- |
| `src/agentcore_rl_toolkit/runtime/sagemaker_mtrl.py` | New: the wrapper and the SageMaker adapter |
| `src/agentcore_rl_toolkit/__init__.py`, `runtime/__init__.py` | Export `sagemaker_mtrl` |
| `pyproject.toml`, `uv.lock` | New `sagemaker_mtrl` extra, with `sagemaker-train>=1.34.0,<2` |
| `tests/runtime/test_sagemaker_rft.py` | Wrapper tests |
| `tests/rollout_gateway/test_sagemaker_sdk_backend.py` | Its SDK stub extends an installed SDK instead of replacing it, so the wrapper tests run in the full suite |
| `designs/agentcore_runtime_app.md`, `designs/README.md`, `AGENTS.md` | Link to this design |
