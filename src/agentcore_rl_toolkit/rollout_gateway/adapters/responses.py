"""OpenAI Responses adapter for agent rollouts.

Speaks POST /v1/responses so a Responses-only client (e.g. the Codex CLI, whose
custom providers support no other wire API) can drive the gateway. Like the other
adapters, each request is rendered with the served model's chat template, sampled as
token ids and folded into the shared TrajectoryManager keyed by session id (the
Bearer key).

The gateway keeps no response state: requests must carry the full ``input``
(``store: false``); ``previous_response_id`` is refused.

Translation keeps a replayed turn equal to the turn the manager recorded:

* ``instructions`` and leading system/developer messages become one system message;
  a later one becomes a user message wrapped in ``<system-reminder>`` (chat templates
  reject a system message past the first).
* The items of one assistant turn (``reasoning``, assistant ``message``,
  ``function_call`` / ``custom_tool_call``) fold into one assistant message with
  ``reasoning_content`` and dict-valued ``tool_calls``; ``*_output`` items become tool
  messages. Wire-only ids are dropped.
* ``custom`` (freeform) tools are offered to the model as functions taking one string
  argument ``input``; a call to one is answered as a ``custom_tool_call``.
* Hosted tools the policy cannot call (``web_search``, ``tool_search``, MCP
  namespaces...) are left out of the prompt.
"""

import json
import logging
import secrets
import time
from typing import Any

from aiohttp import web

from ..render import ParsedOutput
from .common import (
    BaseAdapter,
    Reply,
    context_limit_message,
    flatten_content,
    manager_finish_reason,
    sid_from_bearer,
    tool_call_dict,
)
from .openai import _arguments_as_dict

logger = logging.getLogger(__name__)

# How a freeform tool is offered to the chat template: one string argument. Compared by
# equality in _build_reply to answer a call as a custom_tool_call.
FREEFORM_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {"input": {"type": "string", "description": "The tool's raw (freeform) input."}},
    "required": ["input"],
}
_REMINDER_PREFIX = "<system-reminder>\n"
_REMINDER_SUFFIX = "\n</system-reminder>\n"
_ASSISTANT_ITEMS = {"reasoning", "function_call", "custom_tool_call"}


class ResponsesAdapter(BaseAdapter):
    """OpenAI Responses-compatible HTTP adapter: wire translation and reply framing
    only; the turn machinery is inherited from BaseAdapter."""

    logger = logger
    log_prefix = "responses_adapter"
    max_token_keys = ("max_output_tokens",)
    stop_keys = ()

    def _register_routes(self, app: web.Application) -> None:
        app.router.add_post("/v1/responses", self._run_turn)

    def _session_id(self, request: web.Request, body: dict) -> str:
        return sid_from_bearer(request) or "default"

    def _translate(self, body: dict) -> tuple[list[dict], list[dict] | None]:
        if body.get("previous_response_id"):
            raise _bad_request(
                "previous_response_id is not supported: send the full input with store=false",
                param="previous_response_id",
            )
        items = body.get("input")
        if items is None:
            items = []
        if isinstance(items, str):
            items = [{"type": "message", "role": "user", "content": items}]
        if not isinstance(items, list):
            raise _bad_request("input must be a string or a list of items", param="input")
        translated = _translate_input(body.get("instructions"), items)
        try:
            tools_schema = _tools_to_chat_tools(body.get("tools"))
        except ValueError as e:
            raise _bad_request(str(e), param="tools") from e
        return translated, tools_schema

    def _build_reply(self, parsed, raw_finish, translated, tools_schema) -> Reply:
        freeform = {
            t["function"]["name"] for t in tools_schema or [] if t["function"].get("parameters") == FREEFORM_PARAMETERS
        }
        output, manager_message = _build_reply_parts(parsed, freeform)
        return Reply(
            manager_message=manager_message,
            finish_reason=manager_finish_reason(parsed.tool_uses, raw_finish),
            wire=(output, raw_finish == "length" and not parsed.tool_uses),
        )

    def _context_limit_error(self, *, prompt_tokens: int, max_context_tokens: int) -> web.Response:
        body = _error_body(context_limit_message(prompt_tokens, max_context_tokens), code="context_length_exceeded")
        return web.json_response(body, status=400)

    def _invalid_request_error(self, message: str) -> web.Response:
        return web.json_response(_error_body(message), status=400)

    async def _respond(self, request, body, reply, in_tok, out_tok, stream) -> web.StreamResponse:
        output, truncated = reply.wire
        response = _response_object(body, output, truncated, in_tok, out_tok)
        if stream:
            return await _render_stream(request, response)
        return web.json_response(response)


def _error_body(message: str, *, param: str | None = None, code: str | None = None) -> dict[str, Any]:
    return {"error": {"message": message, "type": "invalid_request_error", "param": param, "code": code}}


def _bad_request(message: str, *, param: str | None = None) -> web.HTTPBadRequest:
    return web.HTTPBadRequest(text=json.dumps(_error_body(message, param=param)), content_type="application/json")


# --- Translation (Responses wire -> chat-template messages) ---


def _output_text(output: Any) -> str:
    """function_call_output.output: a string or a list of content items."""
    return output if isinstance(output, str) else flatten_content(output)


def _reasoning_text(item: dict) -> str:
    content = item.get("content")
    if isinstance(content, list) and content:
        text = "".join(c.get("text", "") for c in content if isinstance(c, dict))
        if text:
            return text
    summary = item.get("summary")
    if isinstance(summary, list):
        return "\n".join(s.get("text", "") for s in summary if isinstance(s, dict) and s.get("text"))
    return ""


def _translate_input(instructions: Any, items: list) -> list[dict]:
    """Responses instructions + input items -> chat-template messages. Pure function."""
    out: list[dict] = []
    if instructions:
        out.append({"role": "system", "content": flatten_content(instructions)})
    turn: dict[str, Any] | None = None  # the assistant message being assembled

    def assistant() -> dict[str, Any]:
        nonlocal turn
        if turn is None:
            turn = {"role": "assistant", "content": ""}
        return turn

    def close_turn() -> None:
        nonlocal turn
        if turn is not None:
            out.append(turn)
            turn = None

    for item in items:
        if not isinstance(item, dict):
            continue
        kind = item.get("type") or ("message" if "role" in item else None)
        if kind == "message" and item.get("role") == "assistant":
            a = assistant()
            a["content"] += flatten_content(item.get("content"))
        elif kind == "message":
            close_turn()
            role = "system" if item.get("role") in ("system", "developer") else "user"
            out.append({"role": role, "content": flatten_content(item.get("content"))})
        elif kind in _ASSISTANT_ITEMS:
            a = assistant()
            if kind == "reasoning":
                if text := _reasoning_text(item):
                    a["reasoning_content"] = a.get("reasoning_content", "") + text
            else:
                args = (
                    _arguments_as_dict(item.get("arguments"))
                    if kind == "function_call"
                    else {"input": item.get("input") or ""}
                )
                a.setdefault("tool_calls", []).append(tool_call_dict(item.get("name") or "tool", args))
        elif kind in ("function_call_output", "custom_tool_call_output"):
            close_turn()
            out.append({"role": "tool", "content": _output_text(item.get("output"))})
        # other items (hosted tool calls, item references) carry nothing to render
    close_turn()
    return _fold_system(out)


def _fold_system(messages: list[dict]) -> list[dict]:
    """One leading system message; later ones become wrapped user messages."""
    head: list[str] = []
    i = 0
    while i < len(messages) and messages[i]["role"] == "system":
        head.append(messages[i]["content"])
        i += 1
    out: list[dict] = [{"role": "system", "content": "\n\n".join(head)}] if head else []
    for m in messages[i:]:
        if m["role"] == "system":
            out.append({"role": "user", "content": _REMINDER_PREFIX + m["content"] + _REMINDER_SUFFIX})
        else:
            out.append(m)
    return out


def _tools_to_chat_tools(tools: Any) -> list[dict] | None:
    """Responses tools -> chat-template tool schema: function tools as-is, freeform
    (custom) tools as one-string-argument functions, hosted tools left out."""
    if tools is None:
        return None
    if not isinstance(tools, list):
        raise ValueError("tools must be a list")
    out: list[dict] = []
    for i, tool in enumerate(tools):
        if not isinstance(tool, dict):
            raise ValueError(f"tools[{i}] must be an object")
        kind = tool.get("type")
        if kind not in ("function", "custom"):
            logger.debug("responses_adapter: tools[%d] of type %r is not offered to the model", i, kind)
            continue
        name = tool.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"tools[{i}].name must be a non-empty string")
        if kind == "function":
            parameters = tool.get("parameters") or {"type": "object", "properties": {}}
            description = tool.get("description", "")
        else:
            parameters = FREEFORM_PARAMETERS
            description = tool.get("description", "")
            fmt = tool.get("format")
            if isinstance(fmt, dict) and fmt.get("definition"):
                description += f"\n\nInput format ({fmt.get('syntax', 'grammar')}):\n{fmt['definition']}"
        out.append(
            {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}
        )
    return out or None


# --- Reply building: parsed output -> Responses output items + manager_message ---


def _build_reply_parts(parsed: ParsedOutput, freeform: set[str]) -> tuple[list[dict], dict[str, Any]]:
    """Return (output items, manager_message).

    manager_message is what _translate_input makes of these items when the client
    echoes them on the next request, so the history match (dict equality) holds.
    """
    output: list[dict] = []
    manager_message: dict[str, Any] = {"role": "assistant", "content": parsed.text or ""}
    if parsed.reasoning:
        output.append(
            {
                "type": "reasoning",
                "id": f"rs_{secrets.token_hex(12)}",
                "summary": [],
                "content": [{"type": "reasoning_text", "text": parsed.reasoning}],
            }
        )
        manager_message["reasoning_content"] = parsed.reasoning
    if parsed.text:
        output.append(
            {
                "type": "message",
                "id": f"msg_{secrets.token_hex(12)}",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": parsed.text, "annotations": []}],
            }
        )
    calls: list[dict] = []
    for tu in parsed.tool_uses:
        name = tu.get("name", "tool")
        args = tu.get("input") or {}
        if not isinstance(args, dict):
            args = {"_raw_arguments": str(args)}
        call_id = f"call_{secrets.token_hex(12)}"
        if name in freeform:
            raw = args.get("input")
            raw = raw if isinstance(raw, str) else json.dumps(args, ensure_ascii=False, sort_keys=True)
            output.append(
                {
                    "type": "custom_tool_call",
                    "id": f"ctc_{secrets.token_hex(12)}",
                    "status": "completed",
                    "call_id": call_id,
                    "name": name,
                    "input": raw,
                }
            )
            calls.append(tool_call_dict(name, {"input": raw}))
        else:
            output.append(
                {
                    "type": "function_call",
                    "id": f"fc_{secrets.token_hex(12)}",
                    "status": "completed",
                    "call_id": call_id,
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False, sort_keys=True),
                }
            )
            calls.append(tool_call_dict(name, args))
    if calls:
        manager_message["tool_calls"] = calls
    if not output:
        output.append(
            {
                "type": "message",
                "id": f"msg_{secrets.token_hex(12)}",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "", "annotations": []}],
            }
        )
    return output, manager_message


# --- Response framing ---


def _response_object(body: dict, output: list[dict], truncated: bool, in_tok: int, out_tok: int) -> dict[str, Any]:
    """A truncated turn (max_output_tokens) is reported as a completed response with
    status "incomplete": Codex treats a response.incomplete event as a failed turn."""
    return {
        "id": f"resp_{secrets.token_hex(12)}",
        "object": "response",
        "created_at": int(time.time()),
        "status": "incomplete" if truncated else "completed",
        "incomplete_details": {"reason": "max_output_tokens"} if truncated else None,
        "model": body.get("model", "acr-gateway"),
        "output": output,
        "parallel_tool_calls": bool(body.get("parallel_tool_calls", True)),
        "tool_choice": body.get("tool_choice", "auto"),
        "tools": body.get("tools") or [],
        "usage": {
            "input_tokens": in_tok,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": out_tok,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": in_tok + out_tok,
        },
    }


def _started(item: dict) -> dict:
    """An output item as announced by response.output_item.added (no content yet)."""
    if item["type"] == "message":
        return {**item, "status": "in_progress", "content": []}
    if item["type"] == "reasoning":
        return {**item, "content": []}
    if item["type"] == "function_call":
        return {**item, "status": "in_progress", "arguments": ""}
    return {**item, "status": "in_progress", "input": ""}


async def _render_stream(request: web.Request, response: dict) -> web.StreamResponse:
    """Emit the Responses SSE stream: response.created, then per output item
    output_item.added, one delta, output_item.done, then response.completed. The turn
    is fully sampled before streaming, so each item carries a single delta."""
    out = web.StreamResponse(
        status=200,
        headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache", "Connection": "keep-alive"},
    )
    await out.prepare(request)
    seq = 0

    async def emit(kind: str, **data: Any) -> None:
        nonlocal seq
        event = {"type": kind, "sequence_number": seq, **data}
        seq += 1
        await out.write(f"event: {kind}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n".encode())

    await emit("response.created", response={**response, "status": "in_progress", "output": []})
    for index, item in enumerate(response["output"]):
        await emit("response.output_item.added", output_index=index, item=_started(item))
        ref = {"item_id": item["id"], "output_index": index}
        if item["type"] == "message":
            text = item["content"][0]["text"]
            part = {"type": "output_text", "text": "", "annotations": []}
            await emit("response.content_part.added", **ref, content_index=0, part=part)
            await emit("response.output_text.delta", **ref, content_index=0, delta=text)
            await emit("response.output_text.done", **ref, content_index=0, text=text)
            await emit("response.content_part.done", **ref, content_index=0, part=item["content"][0])
        elif item["type"] == "reasoning":
            text = item["content"][0]["text"]
            await emit("response.reasoning_text.delta", **ref, content_index=0, delta=text)
            await emit("response.reasoning_text.done", **ref, content_index=0, text=text)
        elif item["type"] == "function_call":
            await emit("response.function_call_arguments.delta", **ref, delta=item["arguments"])
            await emit("response.function_call_arguments.done", **ref, arguments=item["arguments"])
        else:  # custom_tool_call
            await emit("response.custom_tool_call_input.delta", **ref, call_id=item["call_id"], delta=item["input"])
            await emit("response.custom_tool_call_input.done", **ref, call_id=item["call_id"], input=item["input"])
        await emit("response.output_item.done", output_index=index, item=item)
    await emit("response.completed", response=response)
    return out
