import json
from itertools import count

from agentlib.llm import LLMResponse, ToolCall, Usage

_ids = count(1)


def scripted(text: str | None, calls: list[tuple[str, dict]] | None = None) -> LLMResponse:
    """Build an LLMResponse from (text, [(tool_name, args_dict)])."""
    tool_calls = [
        ToolCall(id=f"call_{next(_ids)}", name=name, arguments=json.dumps(args))
        for name, args in (calls or [])
    ]
    message: dict = {"role": "assistant", "content": text}
    if tool_calls:
        message["tool_calls"] = [
            {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.arguments}}
            for tc in tool_calls
        ]
    return LLMResponse(message=message, tool_calls=tool_calls, usage=Usage())


def make_transcript(n_steps: int, result_chars: int) -> list[dict]:
    """System, user, then n_steps (assistant read_file call, tool result) pairs, then a final answer.

    Each tool result is exactly result_chars characters. Tool call ids are unique within the transcript.
    """
    messages: list[dict] = [
        {"role": "system", "content": "You are a codebase explorer. Cite path:line for every claim."},
        {"role": "user", "content": "How does the app handle authentication?"},
    ]
    for i in range(1, n_steps + 1):
        call_id = f"call_m3_{i}"
        messages.append({
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {"name": "read_file", "arguments": json.dumps({"path": f"app/module_{i}.py"})},
            }],
        })
        body = f"# app/module_{i}.py\n" + "x" * result_chars
        messages.append({"role": "tool", "tool_call_id": call_id, "content": body[:result_chars]})
    messages.append({"role": "assistant", "content": "Authentication is handled in app/module_1.py:1."})
    return messages
