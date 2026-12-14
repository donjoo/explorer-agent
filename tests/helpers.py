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
