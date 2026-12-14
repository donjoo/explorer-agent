from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON string, as the API returns it


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0


@dataclass
class LLMResponse:
    message: dict  # the raw assistant message, exactly as it will be stored
    tool_calls: list[ToolCall]
    usage: Usage = field(default_factory=Usage)


class LLM(Protocol):
    def complete(self, messages: list[dict], tools: list[dict]) -> LLMResponse: ...


class ScriptExhausted(RuntimeError):
    pass


class FakeLLM:
    """Returns scripted responses in order and records every call."""

    def __init__(self, script: list[LLMResponse]):
        self.script = list(script)
        self.calls: list[dict] = []

    def complete(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        self.calls.append({"messages": messages, "tools": tools})
        n = len(self.calls)
        if n > len(self.script):
            raise ScriptExhausted(
                f"FakeLLM script exhausted: call #{n} but only {len(self.script)} scripted response(s)"
            )
        return self.script[n - 1]
