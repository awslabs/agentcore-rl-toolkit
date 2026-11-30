"""Integration tests for ``RolloutGateway`` — the assembled serving unit."""

import asyncio
import dataclasses
import json
from contextlib import asynccontextmanager

import pytest
from aiohttp.test_utils import TestClient, TestServer

from agentcore_rl_toolkit.rollout_gateway import BaseTrace, RolloutGateway, TopLogprobs
from agentcore_rl_toolkit.rollout_gateway.render import ParsedOutput
from agentcore_rl_toolkit.rollout_gateway.trajectory import TurnRecord


class FakeRenderer:
    """Deterministic word-level 'tokenizer': one id per whitespace token.

    render() flattens messages (role prefix + content + tool calls) into ids from
    a growing vocab, so a replayed turn is an exact prefix-extension of the
    captured sequence (CLEAN path). A tool call renders as ``CALL <name> k=v``,
    which is also the raw output format parse() recognises — so a scripted
    ``CALL ...`` reply round-trips through the wire echo byte-for-byte.
    """

    def __init__(self):
        self.vocab: dict[str, int] = {}

    def _id(self, tok: str) -> int:
        return self.vocab.setdefault(tok, len(self.vocab) + 1)

    def _encode(self, text: str) -> list[int]:
        return [self._id(t) for t in text.split()]

    def decode(self, ids, skip_special_tokens=False) -> str:
        inv = {v: k for k, v in self.vocab.items()}
        return " ".join(inv.get(i, "?") for i in ids)

    async def render(self, messages, *, tools=None, add_generation_prompt=True):
        ids: list[int] = []
        for m in messages:
            ids += self._encode(f"{m['role']}:")
            ids += self._encode(m.get("content") or "")
            for call in m.get("tool_calls") or []:
                fn = call["function"]
                args = " ".join(f"{k}={v}" for k, v in sorted(fn["arguments"].items()))
                ids += self._encode(f"CALL {fn['name']} {args}")
        if add_generation_prompt:
            ids += self._encode("assistant:")
        return ids

    def get_stop_sequences(self):
        return []

    def parse(self, output_ids, *, finish_reason, tools_schema=None):
        """Split a reply into leading text plus one tool use per ``CALL`` segment,
        mirroring render()'s ``content`` then ``CALL name k=v`` layout."""
        text = self.decode(output_ids)
        parts = text.split()
        if "CALL" not in parts:
            return ParsedOutput(reasoning="", text=text, tool_uses=[], ill_formed=False)
        head = parts[: parts.index("CALL")]
        tool_uses = []
        for seg in " ".join(parts[parts.index("CALL") :]).split("CALL ")[1:]:
            toks = seg.split()
            tool_uses.append({"name": toks[0], "input": dict(p.split("=", 1) for p in toks[1:])})
        return ParsedOutput(reasoning="", text=" ".join(head), tool_uses=tool_uses, ill_formed=False)


class FakeBackend:
    """Returns one scripted reply per generate() call, encoded through the shared
    FakeRenderer vocab. Records every call's prompt_ids / sampling_params / sid."""

    def __init__(self, renderer: FakeRenderer, replies: list[str]):
        self.renderer = renderer
        self.replies = list(replies)
        self.calls: list[dict] = []

    async def generate(self, *, prompt_ids, sampling_params, session_id=None, image_data=None, video_data=None):
        self.calls.append(
            {"prompt_ids": list(prompt_ids), "sampling_params": dict(sampling_params), "session_id": session_id}
        )
        out_ids = self.renderer._encode(self.replies.pop(0))
        return TurnRecord(
            prompt_ids=list(prompt_ids),
            output_ids=out_ids,
            finish_reason="stop",
            output_log_probs=[-0.5] * len(out_ids),
        )


class FakeTopLogprobsBackend(FakeBackend):
    """Also returns a K-wide head per output token when asked: row i = [token, token + 1, ...]."""

    async def generate(
        self,
        *,
        prompt_ids,
        sampling_params,
        session_id=None,
        image_data=None,
        video_data=None,
        num_top_logprobs=0,
    ):
        turn = await super().generate(prompt_ids=prompt_ids, sampling_params=sampling_params, session_id=session_id)
        self.calls[-1]["num_top_logprobs"] = num_top_logprobs
        if not num_top_logprobs:
            return turn
        ids = [[t + j for j in range(num_top_logprobs)] for t in turn.output_ids]
        head = TopLogprobs(ids=ids, logprobs=[[-1.0] * num_top_logprobs for _ in ids])
        return dataclasses.replace(turn, output_top_logprobs=head)


def make_gateway(replies: list[str], **gateway_kwargs) -> tuple[RolloutGateway, FakeBackend]:
    renderer = FakeRenderer()
    backend = FakeBackend(renderer, replies)
    # the renderer doubles as the tokenizer: finish_session only needs .decode()
    gateway = RolloutGateway(backend=backend, renderer=renderer, tokenizer=renderer, **gateway_kwargs)
    return gateway, backend


@asynccontextmanager
async def serve(gateway: RolloutGateway):
    client = TestClient(TestServer(gateway.app))
    await client.start_server()
    try:
        yield client
    finally:
        await client.close()


def bearer(sid: str) -> dict:
    return {"Authorization": f"Bearer {sid}"}


@pytest.mark.asyncio
@pytest.mark.parametrize("history_mode", ["tree", "linear"])
async def test_close_during_async_render_does_not_generate(history_mode):
    entered, release = asyncio.Event(), asyncio.Event()

    class BlockingRenderer(FakeRenderer):
        async def render(self, messages, **kwargs):
            entered.set()
            await release.wait()
            return [1]

    renderer = BlockingRenderer()
    backend = FakeBackend(renderer, ["should not be generated"])
    gateway = RolloutGateway(backend=backend, renderer=renderer, history_mode=history_mode)
    gateway.create_session("closing")
    async with serve(gateway) as client:
        request = asyncio.ensure_future(
            client.post(
                "/v1/chat/completions",
                json={"model": "x", "messages": [{"role": "user", "content": "q"}]},
                headers=bearer("closing"),
            )
        )
        await asyncio.wait_for(entered.wait(), 1)
        finishing = asyncio.create_task(gateway.finish_session("closing"))
        await asyncio.sleep(0)  # shutdown marks the session closed before draining
        assert "closing" in gateway.adapters[0].closed
        release.set()
        response = await asyncio.wait_for(request, 1)
        assert response.status == 503
        assert await asyncio.wait_for(finishing, 1) == []
        assert backend.calls == []


# ---------------------------------------------------------------------------
# full lifecycle: OpenAI tool-calling loop -> one CLEAN TraceRecord
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [None, "linear", "tree"], ids=["default", "linear", "tree"])
@pytest.mark.parametrize("second_protocol", ["openai", "anthropic"])
async def test_history_mode_preserves_served_tokens_on_replay(mode, second_protocol):
    """An echoed assistant message changes tokens when rendered again: defaults heal
    it before sampling; explicitly selecting tree keeps the full replay and forks."""

    class DriftingRenderer(FakeRenderer):
        async def render(self, messages, **kwargs):
            replayed = [
                {**m, "content": (m.get("content") or "").lower()} if m["role"] == "assistant" else m for m in messages
            ]
            return await super().render(replayed, **kwargs)

    renderer = DriftingRenderer()
    backend = FakeBackend(renderer, ["RAW answer", "second answer"])
    gateway = RolloutGateway(
        backend=backend, renderer=renderer, tokenizer=renderer, **({"history_mode": mode} if mode else {})
    )
    assert all(adapter.healer is gateway.healer for adapter in gateway.adapters)
    assert (gateway.healer is None) == (mode == "tree")
    sid = "replayed-history"
    messages = [{"role": "user", "content": "question"}]
    async with serve(gateway) as client:
        gateway.create_session(sid)
        first = await client.post(
            "/v1/chat/completions", json={"model": "m", "messages": messages}, headers=bearer(sid)
        )
        assert first.status == 200
        reply = (await first.json())["choices"][0]["message"]
        messages += [reply, {"role": "user", "content": "continue"}]
        route = "/v1/chat/completions" if second_protocol == "openai" else "/v1/messages"
        second = await client.post(
            route, json={"model": "m", "messages": messages, "max_tokens": 32}, headers=bearer(sid)
        )
        assert second.status == 200
        records = await gateway.finish_session(sid, reward=1.0)

    served = backend.calls[0]["prompt_ids"] + renderer._encode("RAW answer")
    extends_served = backend.calls[1]["prompt_ids"][: len(served)] == served
    assert extends_served == (mode != "tree")
    assert len(records) == (2 if mode == "tree" else 1)
    trained, logprobs = [], []
    for record in records:
        tail = record.token_ids[-record.response_length :]
        trained.extend(t for t, mask in zip(tail, record.loss_mask, strict=True) if mask)
        logprobs.extend(p for p, mask in zip(record.logprobs, record.loss_mask, strict=True) if mask)
    assert trained == renderer._encode("RAW answer second answer")
    assert logprobs == [-0.5] * len(trained)


@pytest.mark.asyncio
async def test_openai_tool_loop_end_to_end():
    gateway, backend = make_gateway(replies=["CALL calculator expr=2+2", "the answer is 4"])
    tools = [{"type": "function", "function": {"name": "calculator", "parameters": {"type": "object"}}}]
    sid = "ep1:solver"

    async with serve(gateway) as client:
        gateway.create_session(sid, sampling_defaults={"temperature": 0.7})

        # turn 1: model calls the tool
        body1 = {"model": "m", "messages": [{"role": "user", "content": "two plus two"}], "tools": tools}
        resp1 = await client.post("/v1/chat/completions", json=body1, headers=bearer(sid))
        assert resp1.status == 200
        choice1 = (await resp1.json())["choices"][0]
        assert choice1["finish_reason"] == "tool_calls"
        call = choice1["message"]["tool_calls"][0]
        assert call["function"]["name"] == "calculator"
        assert json.loads(call["function"]["arguments"]) == {"expr": "2+2"}
        # session sampling defaults reached the backend, keyed by sid
        assert backend.calls[0]["sampling_params"]["temperature"] == 0.7
        assert backend.calls[0]["session_id"] == sid

        # turn 2: echo the assistant tool call + tool result (as an OpenAI client would)
        body2 = {
            "model": "m",
            "messages": [
                {"role": "user", "content": "two plus two"},
                {"role": "assistant", "content": None, "tool_calls": choice1["message"]["tool_calls"]},
                {"role": "tool", "tool_call_id": call["id"], "content": "4"},
            ],
            "tools": tools,
        }
        resp2 = await client.post("/v1/chat/completions", json=body2, headers=bearer(sid))
        assert resp2.status == 200
        choice2 = (await resp2.json())["choices"][0]
        assert choice2["message"]["content"] == "the answer is 4"
        assert choice2["finish_reason"] == "stop"

        # turn 2's prompt exactly extends turn 1's captured sequence (CLEAN)
        captured_turn1 = backend.calls[0]["prompt_ids"] + gateway.renderer._encode("CALL calculator expr=2+2")
        assert backend.calls[1]["prompt_ids"][: len(captured_turn1)] == captured_turn1

        records = await gateway.finish_session(
            sid, base_sample=BaseTrace(rollout_id="ep1"), reward=1.0, extra_metadata={"task": "math"}
        )

    assert len(records) == 1  # CLEAN extension -> a single trainable row
    rec = records[0]
    assert rec.rollout_id == "ep1"
    assert rec.reward == 1.0
    assert rec.metadata["task"] == "math"
    assert rec.metadata["use_tool"] is True
    assert rec.metadata["truncated"] is False
    assert len(rec.loss_mask) == len(rec.logprobs) == rec.response_length

    # exactly the two generated replies are trained; interleaved tool/user prompt
    # tokens inside the response region carry loss_mask=0
    tail = rec.token_ids[-rec.response_length :]
    trained = [tok for tok, m in zip(tail, rec.loss_mask, strict=True) if m]
    assert gateway.renderer.decode(trained) == "CALL calculator expr=2+2 the answer is 4"
    assert sum(rec.loss_mask) == len(trained)
    assert all(lp == -0.5 for lp, m in zip(rec.logprobs, rec.loss_mask, strict=True) if m)
    # finish_session decoded the response tail via the tokenizer
    assert rec.response == "CALL calculator expr=2+2 tool: 4 assistant: the answer is 4"


@pytest.mark.asyncio
async def test_healed_mode_attaches_healer_stats_to_metadata():
    """In linear mode, the session's LinearHealer counters ride out on every record's
    metadata under ``healer`` (the metrics seam), alongside caller extra_metadata."""
    gateway, backend = make_gateway(replies=["CALL calculator expr=2+2", "the answer is 4"], history_mode="linear")
    tools = [{"type": "function", "function": {"name": "calculator", "parameters": {"type": "object"}}}]
    sid = "ep-lin:solver"

    async with serve(gateway) as client:
        gateway.create_session(sid)
        body1 = {"model": "m", "messages": [{"role": "user", "content": "two plus two"}], "tools": tools}
        resp1 = await client.post("/v1/chat/completions", json=body1, headers=bearer(sid))
        choice1 = (await resp1.json())["choices"][0]
        call = choice1["message"]["tool_calls"][0]
        body2 = {
            "model": "m",
            "messages": [
                {"role": "user", "content": "two plus two"},
                {"role": "assistant", "content": None, "tool_calls": choice1["message"]["tool_calls"]},
                {"role": "tool", "tool_call_id": call["id"], "content": "4"},
            ],
            "tools": tools,
        }
        await client.post("/v1/chat/completions", json=body2, headers=bearer(sid))
        records = await gateway.finish_session(sid, reward=1.0, extra_metadata={"task": "math"})

    assert len(records) == 1  # append-only history stays CLEAN -> one row
    md = records[0].metadata
    assert md["task"] == "math"  # caller metadata preserved
    # turn 2 was healed on turn 1; the per-session counter is surfaced.
    assert md["linear_healer"]["healed_turns"] == 1
    assert md["linear_healer"]["nonlinear"] == 0


@pytest.mark.asyncio
async def test_healed_mode_heals_retry_branch():
    """In linear mode a retried turn anchors on the turn it extends: both attempts become
    CLEAN branches."""
    gateway, backend = make_gateway(
        replies=["CALL calculator expr=2+2", "the answer is 4", "it is 4"], history_mode="linear"
    )
    tools = [{"type": "function", "function": {"name": "calculator", "parameters": {"type": "object"}}}]
    sid = "ep-tree:solver"

    async with serve(gateway) as client:
        gateway.create_session(sid)
        body1 = {"model": "m", "messages": [{"role": "user", "content": "two plus two"}], "tools": tools}
        resp1 = await client.post("/v1/chat/completions", json=body1, headers=bearer(sid))
        choice1 = (await resp1.json())["choices"][0]
        call = choice1["message"]["tool_calls"][0]
        body2 = {
            "model": "m",
            "messages": [
                {"role": "user", "content": "two plus two"},
                {"role": "assistant", "content": None, "tool_calls": choice1["message"]["tool_calls"]},
                {"role": "tool", "tool_call_id": call["id"], "content": "4"},
            ],
            "tools": tools,
        }
        await client.post("/v1/chat/completions", json=body2, headers=bearer(sid))
        await client.post("/v1/chat/completions", json=body2, headers=bearer(sid))  # retry turn 2
        records = await gateway.finish_session(sid, reward=1.0)

    turn1 = backend.calls[0]["prompt_ids"] + gateway.renderer._encode("CALL calculator expr=2+2")
    assert backend.calls[1]["prompt_ids"] == backend.calls[2]["prompt_ids"]
    assert backend.calls[1]["prompt_ids"][: len(turn1)] == turn1
    assert len(records) == 2  # one CLEAN record per branch
    stats = records[0].metadata["linear_healer"]
    assert stats["healed_turns"] == 2
    assert stats["nonlinear"] == 1  # the retry


# ---------------------------------------------------------------------------
# a mixed text + parallel tool-call turn reaches the client intact
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mixed_text_and_parallel_tool_calls_reach_the_client():
    """The reply must carry the assistant's text *and* every tool call.

    Withholding either makes the client echo a history that no longer re-renders to
    the sampled tokens, so the next turn drifts and splits off a record (FORK).
    The single-record and trained-token assertions below catch that before any reward metric
    moves, and the damage grows with turn count.
    """
    reply1 = "checking both sums CALL calculator expr=2+2 CALL calculator expr=3+3"
    gateway, backend = make_gateway(replies=[reply1, "the answers are 4 and 6"])
    tools = [{"type": "function", "function": {"name": "calculator", "parameters": {"type": "object"}}}]
    sid = "ep-mixed"

    async with serve(gateway) as client:
        gateway.create_session(sid)
        body1 = {"model": "m", "messages": [{"role": "user", "content": "two sums"}], "tools": tools}
        resp1 = await client.post("/v1/chat/completions", json=body1, headers=bearer(sid))
        msg1 = (await resp1.json())["choices"][0]["message"]

        assert msg1["content"] == "checking both sums"
        assert [json.loads(c["function"]["arguments"])["expr"] for c in msg1["tool_calls"]] == ["2+2", "3+3"]

        # echo the assistant turn back verbatim, then both tool results
        body2 = {
            "model": "m",
            "messages": [
                {"role": "user", "content": "two sums"},
                {"role": "assistant", "content": msg1["content"], "tool_calls": msg1["tool_calls"]},
                {"role": "tool", "tool_call_id": msg1["tool_calls"][0]["id"], "content": "4"},
                {"role": "tool", "tool_call_id": msg1["tool_calls"][1]["id"], "content": "6"},
            ],
            "tools": tools,
        }
        resp2 = await client.post("/v1/chat/completions", json=body2, headers=bearer(sid))
        assert resp2.status == 200

        records = await gateway.finish_session(sid, base_sample=BaseTrace(rollout_id="ep-mixed"))

    assert len(records) == 1  # no drift -> one branch, not a fork
    rec = records[0]
    tail = rec.token_ids[-rec.response_length :]
    trained = [tok for tok, m in zip(tail, rec.loss_mask, strict=True) if m]
    assert gateway.renderer.decode(trained) == f"{reply1} the answers are 4 and 6"


# ---------------------------------------------------------------------------
# one sid across both wire protocols -> one shared trajectory tree
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_openai_and_anthropic_turns_fold_into_one_trajectory():
    gateway, _ = make_gateway(replies=["four", "fourteen"])
    sid = "ep2:mixed"

    async with serve(gateway) as client:
        gateway.create_session(sid)

        # turn 1 over the OpenAI wire
        body1 = {"model": "m", "messages": [{"role": "user", "content": "two plus two"}]}
        resp1 = await client.post("/v1/chat/completions", json=body1, headers=bearer(sid))
        assert resp1.status == 200
        assert (await resp1.json())["choices"][0]["message"]["content"] == "four"

        # turn 2 over the Anthropic wire, replaying turn 1 as history
        body2 = {
            "model": "m",
            "max_tokens": 128,
            "messages": [
                {"role": "user", "content": "two plus two"},
                {"role": "assistant", "content": "four"},
                {"role": "user", "content": "add ten"},
            ],
        }
        resp2 = await client.post("/v1/messages", json=body2, headers=bearer(sid))
        assert resp2.status == 200
        data2 = await resp2.json()
        assert data2["role"] == "assistant"
        assert data2["content"][0] == {"type": "text", "text": "fourteen"}
        assert data2["stop_reason"] == "end_turn"

        records = await gateway.finish_session(sid, reward=0.5)

    # both protocol turns landed in the SAME tree and linearized into one row
    assert len(records) == 1
    assert sum(records[0].loss_mask) == 2  # "four" + "fourteen"
    assert records[0].reward == 0.5


# ---------------------------------------------------------------------------
# sub-agent fork: divergent system prompt under one sid -> two records
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sub_agent_fork_under_one_sid():
    gateway, _ = make_gateway(replies=["done main", "done sub"])
    sid = "ep3:harness"

    async with serve(gateway) as client:
        gateway.create_session(sid)
        for system, user in [
            ("you are the main agent", "do the task"),
            ("you are a sub agent", "explore the repo"),
        ]:
            body = {
                "model": "m",
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            }
            resp = await client.post("/v1/chat/completions", json=body, headers=bearer(sid))
            assert resp.status == 200

        records = await gateway.finish_session(sid)

    # the sub-agent's system prompt doesn't match the parent's branch -> forked leaf
    assert len(records) == 2
    trained_texts = set()
    for rec in records:
        tail = rec.token_ids[-rec.response_length :]
        trained_texts.add(gateway.renderer.decode([t for t, m in zip(tail, rec.loss_mask, strict=True) if m]))
    assert trained_texts == {"done main", "done sub"}


# ---------------------------------------------------------------------------
# session lifecycle guards
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_session_lifecycle_guards():
    gateway, _ = make_gateway(replies=["ok"])
    sid = "ep4:solo"

    async with serve(gateway) as client:
        gateway.create_session(sid)
        with pytest.raises(ValueError):
            gateway.create_session(sid)

        body = {"model": "m", "messages": [{"role": "user", "content": "go"}]}
        resp = await client.post("/v1/chat/completions", json=body, headers=bearer(sid))
        assert resp.status == 200

        records = await gateway.finish_session(sid)
        assert len(records) == 1

        # finish closed the sid on EVERY adapter: stragglers on both wires get 503
        resp = await client.post("/v1/chat/completions", json=body, headers=bearer(sid))
        assert resp.status == 503
        anth_body = {"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "go"}]}
        resp = await client.post("/v1/messages", json=anth_body, headers=bearer(sid))
        assert resp.status == 503

        # idempotent: a second finish returns []
        assert await gateway.finish_session(sid) == []


@pytest.mark.asyncio
async def test_drop_session_discards_trajectory():
    gateway, _ = make_gateway(replies=["ok"])
    sid = "ep5:dropped"

    async with serve(gateway) as client:
        gateway.create_session(sid)
        body = {"model": "m", "messages": [{"role": "user", "content": "go"}]}
        resp = await client.post("/v1/chat/completions", json=body, headers=bearer(sid))
        assert resp.status == 200

        await gateway.drop_session(sid)
        assert await gateway.finish_session(sid) == []


@pytest.mark.asyncio
async def test_max_turns_per_sid_returns_429():
    gateway, _ = make_gateway(replies=["one", "never"], max_turns_per_sid=1)
    sid = "ep6:capped"

    async with serve(gateway) as client:
        gateway.create_session(sid)
        body = {"model": "m", "messages": [{"role": "user", "content": "go"}]}
        resp = await client.post("/v1/chat/completions", json=body, headers=bearer(sid))
        assert resp.status == 200
        resp = await client.post("/v1/chat/completions", json=body, headers=bearer(sid))
        assert resp.status == 429
        assert (await resp.json())["error"]["type"] == "rate_limit_error"


@pytest.mark.asyncio
async def test_max_context_tokens_returns_context_window_error():
    gateway, backend = make_gateway(replies=["never sampled"])
    sid = "ep7:tiny"

    async with serve(gateway) as client:
        # prompt renders to 3 ids ("user:", "hi", "assistant:") > budget of 2
        gateway.create_session(sid, max_context_tokens=2)
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        resp = await client.post("/v1/chat/completions", json=body, headers=bearer(sid))
        assert resp.status == 400
        error = (await resp.json())["error"]
        assert error["type"] == "invalid_request_error"
        assert error["code"] == "context_length_exceeded"
        assert error["message"] == (
            "This model's maximum context length is 2 tokens. "
            "However, your prompt contains 3 input tokens, which leaves no room for output tokens. "
            "Please reduce the length of the messages."
        )
        assert backend.calls == []  # backend never invoked

        # a rejected input is not part of the trajectory
        assert await gateway.finish_session(sid) == []


@pytest.mark.asyncio
async def test_anthropic_max_context_tokens_returns_context_window_error():
    gateway, backend = make_gateway(replies=["never sampled"])
    sid = "ep7:anthropic-tiny"

    async with serve(gateway) as client:
        gateway.create_session(sid, max_context_tokens=2)
        body = {"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}
        resp = await client.post("/v1/messages", json=body, headers=bearer(sid))
        assert resp.status == 400
        error = await resp.json()
        assert error["type"] == "error"
        assert error["error"]["type"] == "invalid_request_error"
        assert "maximum context length is 2 tokens" in error["error"]["message"]
        assert backend.calls == []
        assert await gateway.finish_session(sid) == []


@pytest.mark.asyncio
async def test_backend_min_new_tokens_treats_small_room_as_context_window_error():
    """A backend floor (SageMaker: maxTokens >= 512) makes room below it count as exhausted."""
    gateway, backend = make_gateway(replies=["hello"])
    backend.min_new_tokens = 4
    sid = "ep7:floor"

    async with serve(gateway) as client:
        # prompt renders to 3 ids: a budget of 6 leaves 3 < 4 tokens of room
        gateway.create_session(sid, max_context_tokens=6)
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        resp = await client.post("/v1/chat/completions", json=body, headers=bearer(sid))
        assert resp.status == 400
        assert (await resp.json())["error"]["code"] == "context_length_exceeded"
        assert backend.calls == []

        # a budget of 7 leaves exactly the floor: sampled, clamped to the room left
        sid2 = "ep7:floor-ok"
        gateway.create_session(sid2, max_context_tokens=7)
        resp = await client.post("/v1/chat/completions", json=body, headers=bearer(sid2))
        assert resp.status == 200
        (call,) = backend.calls
        assert call["sampling_params"]["max_new_tokens"] == 4


# ---------------------------------------------------------------------------
# streaming + shared endpoints + adapter selection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_openai_streaming_turn_is_captured():
    gateway, _ = make_gateway(replies=["hello there"])
    sid = "ep8:stream"

    async with serve(gateway) as client:
        gateway.create_session(sid)
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True}
        resp = await client.post("/v1/chat/completions", json=body, headers=bearer(sid))
        assert resp.status == 200
        assert resp.headers["Content-Type"].startswith("text/event-stream")

        text = await resp.text()
        lines = [line for line in text.splitlines() if line.startswith("data: ")]
        assert lines[-1] == "data: [DONE]"
        chunks = [json.loads(line[len("data: ") :]) for line in lines[:-1]]
        deltas = [c["choices"][0]["delta"] for c in chunks]
        assert {"role": "assistant"} in deltas
        assert {"content": "hello there"} in deltas
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"

        # the streamed turn still lands in the trajectory
        records = await gateway.finish_session(sid)

    assert len(records) == 1
    assert sum(records[0].loss_mask) == 2  # "hello there"


@pytest.mark.asyncio
async def test_health_and_count_tokens_endpoints():
    gateway, _ = make_gateway(replies=[])

    async with serve(gateway) as client:
        for path in ("/healthz", "/v1/models"):
            resp = await client.get(path)
            assert resp.status == 200
            assert (await resp.json()) == {"ok": True}

        resp = await client.post("/v1/messages/count_tokens", json={"messages": []})
        assert resp.status == 200
        assert (await resp.json()) == {"input_tokens": 0}


@pytest.mark.asyncio
async def test_adapter_subset_mounts_only_requested_routes():
    gateway, _ = make_gateway(replies=["hi"], adapters=["openai"])

    async with serve(gateway) as client:
        body = {"model": "m", "messages": [{"role": "user", "content": "hey"}]}
        resp = await client.post("/v1/chat/completions", json=body, headers=bearer("s"))
        assert resp.status == 200
        resp = await client.post("/v1/messages", json=body, headers=bearer("s"))
        assert resp.status == 404


@pytest.mark.asyncio
async def test_top_logprobs_follow_trained_tokens():
    renderer = FakeRenderer()
    backend = FakeTopLogprobsBackend(renderer, ["first reply", "second reply"])
    gateway = RolloutGateway(backend=backend, renderer=renderer, tokenizer=renderer)
    sid = "ep1"

    async with serve(gateway) as client:
        gateway.create_session(sid, num_top_logprobs=3)
        messages = [{"role": "user", "content": "hi"}]
        for _ in range(2):
            resp = await client.post(
                "/v1/chat/completions", json={"model": "m", "messages": messages}, headers=bearer(sid)
            )
            assert resp.status == 200
            reply = (await resp.json())["choices"][0]["message"]
            messages = messages + [reply, {"role": "user", "content": "more"}]
        (rec,) = await gateway.finish_session(sid, base_sample=BaseTrace(rollout_id=sid))

    assert [call["num_top_logprobs"] for call in backend.calls] == [3, 3]
    response = rec.token_ids[-rec.response_length :]
    covered = {}
    for offset, head in rec.top_logprobs:
        for i, row in enumerate(head.ids):
            covered[offset + i] = row
    # exactly the trained tokens carry a head, each from that token's own position
    assert sorted(covered) == [i for i, m in enumerate(rec.loss_mask) if m]
    assert all(row == [response[i] + j for j in range(3)] for i, row in covered.items())


def test_top_logprobs_need_a_capable_backend():
    gateway, _ = make_gateway(replies=[])
    with pytest.raises(ValueError, match="FakeBackend cannot return top logprobs"):
        gateway.create_session("s", num_top_logprobs=2)


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
@pytest.mark.asyncio
async def test_rejected_sampling_params_fail_the_turn_before_generation(path):
    gateway, backend = make_gateway(replies=["unused"])
    seen = []

    def validate(params):
        seen.append(params)
        if params.get("temperature") != 1.0:
            raise ValueError("temperature must be 1.0")

    body = {"model": "m", "max_tokens": 16, "temperature": 0.5, "messages": [{"role": "user", "content": "hi"}]}
    async with serve(gateway) as client:
        gateway.create_session("s", sampling_defaults={"temperature": 1.0}, validate_sampling_params=validate)
        resp = await client.post(path, json=body, headers=bearer("s"))
        assert resp.status == 400
        assert "temperature must be 1.0" in json.dumps(await resp.json())
        resp = await client.post(path, json={**body, "temperature": 1.0}, headers=bearer("s"))
        assert resp.status == 200
    assert [p["temperature"] for p in seen] == [0.5, 1.0]  # the merged params, after the agent's override
    assert len(backend.calls) == 1


class EmissionOrderRenderer(FakeRenderer):
    """Renders tool-call arguments in their dict order, as chat templates do (``tojson``
    keeps key order), so a reordered echo renders to different tokens."""

    async def render(self, messages, *, tools=None, add_generation_prompt=True):
        ids: list[int] = []
        for m in messages:
            ids += self._encode(f"{m['role']}:")
            ids += self._encode(m.get("content") or "")
            for call in m.get("tool_calls") or []:
                fn = call["function"]
                args = " ".join(f"{k}={v}" for k, v in fn["arguments"].items())
                ids += self._encode(f"CALL {fn['name']} {args}")
        if add_generation_prompt:
            ids += self._encode("assistant:")
        return ids


@pytest.mark.asyncio
async def test_openai_tool_call_arguments_keep_the_models_key_order():
    """The wire arguments keep the order the model emitted, so a client that echoes the
    reply re-renders to the served tokens: one record in tree mode, no FORK."""
    renderer = EmissionOrderRenderer()
    backend = FakeBackend(renderer, ["CALL edit zeta=1 alpha=2", "done"])
    gateway = RolloutGateway(backend=backend, renderer=renderer, tokenizer=renderer, history_mode="tree")
    tools = [{"type": "function", "function": {"name": "edit", "parameters": {"type": "object"}}}]
    sid = "ep:key-order"

    async with serve(gateway) as client:
        gateway.create_session(sid)
        body = {"model": "m", "messages": [{"role": "user", "content": "go"}], "tools": tools}
        resp = await client.post("/v1/chat/completions", json=body, headers=bearer(sid))
        message = (await resp.json())["choices"][0]["message"]
        call = message["tool_calls"][0]
        # a JSON string in the model's key order (zeta before alpha), not sorted
        assert call["function"]["arguments"] == '{"zeta": "1", "alpha": "2"}'

        body["messages"] = [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": None, "tool_calls": message["tool_calls"]},
            {"role": "tool", "tool_call_id": call["id"], "content": "ok"},
        ]
        assert (await client.post("/v1/chat/completions", json=body, headers=bearer(sid))).status == 200

        # the echoed turn re-renders to exactly the tokens served for it
        served = backend.calls[0]["prompt_ids"] + renderer._encode("CALL edit zeta=1 alpha=2")
        assert backend.calls[1]["prompt_ids"][: len(served)] == served
        records = await gateway.finish_session(sid)

    assert len(records) == 1
