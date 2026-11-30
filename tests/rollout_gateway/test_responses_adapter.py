"""ResponsesAdapter: Responses wire <-> chat-template messages, the replay invariant the
trajectory manager relies on, SSE framing, and an end-to-end capture."""

import json

import pytest
from aiohttp.test_utils import TestClient, TestServer

from agentcore_rl_toolkit.rollout_gateway import RolloutGateway
from agentcore_rl_toolkit.rollout_gateway.adapters import ResponsesAdapter
from agentcore_rl_toolkit.rollout_gateway.adapters.responses import (
    FREEFORM_PARAMETERS,
    _build_reply_parts,
    _tools_to_chat_tools,
    _translate_input,
)
from agentcore_rl_toolkit.rollout_gateway.render import ParsedOutput
from agentcore_rl_toolkit.rollout_gateway.trajectory import TurnRecord

from .test_adapters import FakeBackend, FakeRenderer

SHELL = {
    "type": "function",
    "name": "exec_command",
    "description": "Run a command",
    "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
    "strict": False,
}
PATCH = {
    "type": "custom",
    "name": "apply_patch",
    "description": "Edit files",
    "format": {"type": "grammar", "syntax": "lark", "definition": "start: patch"},
}


def test_input_items_become_chat_messages():
    items = [
        {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "be careful"}]},
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "list files"}]},
        {"type": "reasoning", "id": "rs_1", "summary": [], "content": [{"type": "reasoning_text", "text": "use ls"}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Listing."}]},
        {"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "exec_command", "arguments": '{"cmd": "ls"}'},
        {"type": "function_call_output", "call_id": "c1", "output": "a.txt\n"},
        {"type": "custom_tool_call", "call_id": "c2", "name": "apply_patch", "input": "*** Begin Patch"},
        {"type": "custom_tool_call_output", "call_id": "c2", "output": [{"type": "input_text", "text": "ok"}]},
        {"type": "message", "role": "developer", "content": "mid-list note"},
        {"type": "web_search_call", "id": "ws_1"},
    ]
    assert _translate_input("You are Codex.", items) == [
        {"role": "system", "content": "You are Codex.\n\nbe careful"},
        {"role": "user", "content": "list files"},
        {
            "role": "assistant",
            "content": "Listing.",
            "reasoning_content": "use ls",
            "tool_calls": [{"type": "function", "function": {"name": "exec_command", "arguments": {"cmd": "ls"}}}],
        },
        {"role": "tool", "content": "a.txt\n"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"type": "function", "function": {"name": "apply_patch", "arguments": {"input": "*** Begin Patch"}}}
            ],
        },
        {"role": "tool", "content": "ok"},
        {"role": "user", "content": "<system-reminder>\nmid-list note\n</system-reminder>\n"},
    ]


def test_tools_keep_functions_offer_freeform_as_one_string_and_drop_hosted():
    tools = _tools_to_chat_tools([SHELL, PATCH, {"type": "web_search"}, {"type": "namespace", "name": "mcp"}])
    assert [t["function"]["name"] for t in tools] == ["exec_command", "apply_patch"]
    assert tools[0]["function"]["parameters"] == SHELL["parameters"]
    assert tools[1]["function"]["parameters"] == FREEFORM_PARAMETERS
    assert "start: patch" in tools[1]["function"]["description"]
    assert _tools_to_chat_tools([{"type": "web_search"}]) is None
    with pytest.raises(ValueError):
        _tools_to_chat_tools([{"type": "function"}])


@pytest.mark.parametrize(
    "parsed",
    [
        ParsedOutput(reasoning="think", text="", tool_uses=[{"name": "exec_command", "input": {"cmd": "ls -la"}}]),
        ParsedOutput(reasoning="", text="Done.", tool_uses=[]),
        ParsedOutput(reasoning="r", text="Patching.", tool_uses=[{"name": "apply_patch", "input": {"input": "P"}}]),
        ParsedOutput(reasoning="", text="", tool_uses=[]),
    ],
)
def test_a_replayed_turn_translates_back_to_the_recorded_turn(parsed):
    """The client echoes our output items next turn; the history match (dict equality)
    needs them to translate to exactly the manager_message we recorded."""
    output, manager_message = _build_reply_parts(parsed, freeform={"apply_patch"})
    echoed = json.loads(json.dumps(output))  # what the client stores and sends back
    assert _translate_input(None, echoed) == [manager_message]


def test_freeform_calls_are_answered_as_custom_tool_calls():
    parsed = ParsedOutput(reasoning="", text="", tool_uses=[{"name": "apply_patch", "input": {"input": "*** Begin"}}])
    output, _ = _build_reply_parts(parsed, freeform={"apply_patch"})
    assert output[0]["type"] == "custom_tool_call" and output[0]["input"] == "*** Begin"
    output, _ = _build_reply_parts(
        ParsedOutput(reasoning="", text="", tool_uses=[{"name": "exec_command", "input": {"cmd": "ls"}}]),
        freeform=set(),
    )
    assert output[0]["type"] == "function_call" and json.loads(output[0]["arguments"]) == {"cmd": "ls"}


class ScriptedRenderer(FakeRenderer):
    """FakeRenderer whose parse() returns scripted outputs (reasoning / tool calls)."""

    def __init__(self, outputs):
        super().__init__()
        self.outputs = list(outputs)

    def parse(self, output_ids, *, finish_reason, tools_schema=None):
        return self.outputs.pop(0)


async def _client(adapter):
    client = TestClient(TestServer(adapter.app))
    await client.start_server()
    return client


def _events(raw: str) -> list[dict]:
    return [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: ")]


@pytest.mark.asyncio
async def test_stream_frames_every_item_and_completes_with_usage():
    parsed = ParsedOutput(
        reasoning="plan", text="Running ls.", tool_uses=[{"name": "exec_command", "input": {"cmd": "ls"}}]
    )
    renderer = ScriptedRenderer([parsed])
    adapter = ResponsesAdapter(backend=FakeBackend(renderer, ["x y z"]), renderer=renderer, tokenizer=None)
    client = await _client(adapter)
    try:
        body = {"model": "m", "stream": True, "store": False, "input": "list files", "tools": [SHELL]}
        resp = await client.post("/v1/responses", json=body, headers={"Authorization": "Bearer s1"})
        assert resp.status == 200 and resp.content_type == "text/event-stream"
        events = _events(await resp.text())
    finally:
        await client.close()
    kinds = [e["type"] for e in events]
    assert kinds[0] == "response.created" and kinds[-1] == "response.completed"
    assert [e["sequence_number"] for e in events] == list(range(len(events)))
    done = [e["item"] for e in events if e["type"] == "response.output_item.done"]
    assert [i["type"] for i in done] == ["reasoning", "message", "function_call"]
    assert "response.output_text.delta" in kinds and "response.function_call_arguments.delta" in kinds
    final = events[-1]["response"]
    assert final["status"] == "completed" and final["output"] == done
    assert final["usage"]["input_tokens"] > 0 and final["usage"]["output_tokens"] == 3
    assert final["usage"]["input_tokens_details"] == {"cached_tokens": 0}


@pytest.mark.asyncio
async def test_a_truncated_turn_still_completes_but_says_incomplete():
    class Truncating(FakeBackend):
        async def generate(self, **kw):
            turn = await super().generate(**kw)
            return TurnRecord(
                prompt_ids=turn.prompt_ids,
                output_ids=turn.output_ids,
                finish_reason="length",
                output_log_probs=turn.output_log_probs,
            )

    renderer = FakeRenderer()
    adapter = ResponsesAdapter(backend=Truncating(renderer, ["partial"]), renderer=renderer, tokenizer=None)
    client = await _client(adapter)
    try:
        resp = await client.post(
            "/v1/responses", json={"model": "m", "input": "hi"}, headers={"Authorization": "Bearer s"}
        )
        data = await resp.json()
    finally:
        await client.close()
    assert data["status"] == "incomplete"
    assert data["incomplete_details"] == {"reason": "max_output_tokens"}


@pytest.mark.asyncio
async def test_previous_response_id_and_bad_input_are_refused():
    renderer = FakeRenderer()
    adapter = ResponsesAdapter(backend=FakeBackend(renderer, []), renderer=renderer, tokenizer=None)
    client = await _client(adapter)
    try:
        for body in ({"model": "m", "input": "hi", "previous_response_id": "resp_1"}, {"model": "m", "input": 3}):
            resp = await client.post("/v1/responses", json=body, headers={"Authorization": "Bearer s"})
            assert resp.status == 400
            assert (await resp.json())["error"]["type"] == "invalid_request_error"
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_two_turns_capture_one_clean_trajectory_through_the_gateway():
    """Mounted by default; the client resends the full input with our output items."""
    renderer = FakeRenderer()
    backend = FakeBackend(renderer, ["four", "fourteen"])
    gateway = RolloutGateway(backend=backend, renderer=renderer, history_mode="tree")
    client = await _client(gateway)
    sid = "codex-rollout"
    headers = {"Authorization": f"Bearer {sid}"}
    try:
        first = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "two plus two"}]}]
        r1 = await client.post(
            "/v1/responses", json={"model": "m", "instructions": "math", "input": first}, headers=headers
        )
        out1 = (await r1.json())["output"]
        assert out1[0]["content"][0]["text"] == "four"
        second = [*first, *out1, {"type": "message", "role": "user", "content": "add ten"}]
        r2 = await client.post(
            "/v1/responses", json={"model": "m", "instructions": "math", "input": second}, headers=headers
        )
        assert (await r2.json())["output"][0]["content"][0]["text"] == "fourteen"
        records = await gateway.finish_session(sid, reward=1.0)
    finally:
        await client.close()
    assert len(records) == 1 and sum(records[0].loss_mask) == 2
