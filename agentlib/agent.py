import json
from dataclasses import dataclass
from typing import Callable

from agentlib.llm import LLM, ToolCall


@dataclass
class RunResult:
    status: str
    output: str | None
    steps: int


class Agent:
    def __init__(
        self,
        llm: LLM,
        tools: dict[str, Callable[..., str]],
        system_prompt: str,
        max_steps: int = 20,
        tool_schemas: list[dict] | None = None,
    ):
        self.llm = llm
        self.tools = tools
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.tool_schemas = tool_schemas or []
        self.transcript: list[dict] = []

    def run(self, task: str) -> RunResult:
        self.transcript = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": task},
        ]
        for step in range(1, self.max_steps + 1):
            response = self.llm.complete(self._view(), self.tool_schemas)
            self.transcript.append(response.message)

            if not response.tool_calls:
                return RunResult(status="done", output=response.message.get("content"), steps=step)

            for tool_call in response.tool_calls:
                self.transcript.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": self._execute(tool_call),
                })

        return RunResult(status="max_steps", output=None, steps=self.max_steps)

    def _view(self) -> list[dict]:
        """Messages sent to the model. Whole transcript for now; M3 plugs in here."""
        return list(self.transcript)

    def _execute(self, tool_call: ToolCall) -> str:
        """Run one tool call. Every failure becomes an "Error: ..." string for the model."""
        tool = self.tools.get(tool_call.name)
        if tool is None:
            return f"Error: unknown tool '{tool_call.name}'"
        try:
            args = json.loads(tool_call.arguments or "{}")
        except json.JSONDecodeError as e:
            return f"Error: invalid JSON arguments for '{tool_call.name}': {e}"
        if not isinstance(args, dict):
            return f"Error: arguments for '{tool_call.name}' must be a JSON object"
        try:
            return str(tool(**args))
        except Exception as e:
            return f"Error: {type(e).__name__}: {e}"
