from dataclasses import dataclass
from typing import Callable

from agentlib.context import ContextManager
from agentlib.llm import LLM
from agentlib.tools import ToolRegistry


@dataclass
class RunResult:
    status: str
    output: str | None
    steps: int


class Agent:
    def __init__(
        self,
        llm: LLM,
        tools: ToolRegistry | dict[str, Callable[..., str]],
        system_prompt: str,
        max_steps: int = 20,
        tool_schemas: list[dict] | None = None,
        context: ContextManager | None = None,
    ):
        self.llm = llm
        # A plain {name: callable} dict is wrapped, so the registry is the only place tools run.
        self.tools = tools if isinstance(tools, ToolRegistry) else ToolRegistry.from_mapping(tools)
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.tool_schemas = tool_schemas if tool_schemas is not None else self.tools.schemas()
        self.context = context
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
                    "content": self.tools.execute(tool_call.name, tool_call.arguments),
                })

        return RunResult(status="max_steps", output=None, steps=self.max_steps)

    def _view(self) -> list[dict]:
        """Messages sent to the model: the managed view if a ContextManager is set, else the whole transcript."""
        if self.context is not None:
            return self.context.build(self.transcript)
        return list(self.transcript)
