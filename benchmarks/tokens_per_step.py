"""Baseline: tokens sent to the model per step, for four context configurations.

Drives the Agent offline with a FakeLLM that makes 20 read_file calls (about 2,000 chars
each), then answers. Prints one row per step and saves every row to a CSV for M7's chart.

    python benchmarks/tokens_per_step.py [--budget 2500] [--out benchmarks/tokens_per_step.csv]
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentlib.agent import Agent  # noqa: E402
from agentlib.context import ClearOldToolResults, ContextManager, PinnedWindow, estimate_tokens  # noqa: E402
from agentlib.llm import FakeLLM, LLMResponse, ToolCall  # noqa: E402
from agentlib.tools import ToolRegistry, tool  # noqa: E402

N_CALLS = 20
RESULT_CHARS = 2000


@tool
def read_file(path: str) -> str:
    """Read a file in the repo."""
    return (f"# {path}\n" + "x" * RESULT_CHARS)[:RESULT_CHARS]


class MeasuringLLM(FakeLLM):
    """FakeLLM that records the estimated size of what it is sent on each call."""

    def __init__(self, script):
        super().__init__(script)
        self.sent: list[int] = []

    def complete(self, messages, tools):
        self.sent.append(estimate_tokens(messages))
        return super().complete(messages, tools)


def script() -> list[LLMResponse]:
    responses = []
    for i in range(1, N_CALLS + 1):
        call = ToolCall(id=f"call_{i}", name="read_file", arguments=json.dumps({"path": f"app/module_{i}.py"}))
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": call.id, "type": "function",
                            "function": {"name": call.name, "arguments": call.arguments}}],
        }
        responses.append(LLMResponse(message=message, tool_calls=[call]))
    responses.append(LLMResponse(message={"role": "assistant", "content": "Done."}, tool_calls=[]))
    return responses


def configs(budget: int) -> dict[str, ContextManager | None]:
    return {
        "none": None,
        "A": ContextManager([ClearOldToolResults()], budget),
        "B": ContextManager([PinnedWindow()], budget),
        "A+B": ContextManager([ClearOldToolResults(), PinnedWindow()], budget),
    }


def run(budget: int) -> list[dict]:
    rows = []
    for name, context in configs(budget).items():
        llm = MeasuringLLM(script())
        agent = Agent(llm, ToolRegistry([read_file]), "You are a codebase explorer.",
                      max_steps=N_CALLS + 5, context=context)
        result = agent.run("How does the app handle authentication?")
        assert result.status == "done", f"{name}: {result}"
        cumulative = 0
        for step, sent in enumerate(llm.sent, start=1):
            cumulative += sent
            rows.append({"config": name, "step": step, "tokens_sent": sent, "cumulative_tokens": cumulative})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--budget", type=int, default=2500)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "tokens_per_step.csv")
    args = parser.parse_args()

    rows = run(args.budget)

    names = list(configs(args.budget))
    by = {(r["config"], r["step"]): r for r in rows}
    steps = sorted({r["step"] for r in rows})
    print(f"budget {args.budget} tokens; each cell is tokens sent / cumulative")
    print(f"{'step':>4}  " + "  ".join(f"{n:>15}" for n in names))
    for s in steps:
        cells = [f"{by[n, s]['tokens_sent']:>6} / {by[n, s]['cumulative_tokens']:>6}" for n in names]
        print(f"{s:>4}  " + "  ".join(cells))

    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["config", "step", "tokens_sent", "cumulative_tokens"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
