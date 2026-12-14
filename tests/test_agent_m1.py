import copy

from agentlib.agent import Agent
from agentlib.llm import FakeLLM
from tests.helpers import scripted


class SnapshotLLM(FakeLLM):
    """FakeLLM that also deep-copies the messages at each call, so later mutation is visible."""

    def __init__(self, script):
        super().__init__(script)
        self.snapshots: list[list[dict]] = []

    def complete(self, messages, tools):
        self.snapshots.append(copy.deepcopy(messages))
        return super().complete(messages, tools)


def tool_messages(messages):
    return [m for m in messages if m.get("role") == "tool"]


def test_runs_until_no_tool_calls():
    executed = []

    def echo(text):
        executed.append(text)
        return f"echo: {text}"

    llm = FakeLLM([scripted(None, [("echo", {"text": "hi"})]), scripted("all done")])
    result = Agent(llm, {"echo": echo}, "sys").run("say hi")

    assert result.status == "done"
    assert result.steps == 2
    assert result.output == "all done"
    assert executed == ["hi"]


def test_tool_error_is_returned_to_model():
    def boom():
        raise ValueError("kaboom")

    llm = SnapshotLLM([scripted(None, [("boom", {})]), scripted("recovered")])
    result = Agent(llm, {"boom": boom}, "sys").run("go")

    assert result.status == "done"
    tools = tool_messages(llm.snapshots[1])
    assert len(tools) == 1
    assert tools[0]["content"].startswith("Error:")
    assert "kaboom" in tools[0]["content"]


def test_unknown_tool_name_is_an_error_string():
    llm = SnapshotLLM([scripted(None, [("nope", {})]), scripted("ok")])
    result = Agent(llm, {}, "sys").run("go")

    assert result.status == "done"
    tools = tool_messages(llm.snapshots[1])
    assert len(tools) == 1
    assert tools[0]["content"].startswith("Error:")
    assert "nope" in tools[0]["content"]


def test_parallel_tool_calls_keep_order_and_ids():
    first = scripted(None, [("echo", {"text": "a"}), ("echo", {"text": "b"})])
    llm = SnapshotLLM([first, scripted("done")])
    Agent(llm, {"echo": lambda text: text}, "sys").run("go")

    tools = tool_messages(llm.snapshots[1])
    assert [t["tool_call_id"] for t in tools] == [tc.id for tc in first.tool_calls]
    assert [t["content"] for t in tools] == ["a", "b"]


def test_transcript_is_append_only():
    llm = SnapshotLLM([
        scripted("thinking", [("echo", {"text": "1"})]),
        scripted(None, [("echo", {"text": "2"}), ("nope", {})]),
        scripted("final"),
    ])
    Agent(llm, {"echo": lambda text: text}, "sys").run("go")

    assert len(llm.snapshots) == 3
    assert llm.snapshots[0][0] == {"role": "system", "content": "sys"}
    assert llm.snapshots[0][1] == {"role": "user", "content": "go"}
    for earlier, later in zip(llm.snapshots, llm.snapshots[1:]):
        assert len(later) > len(earlier)
        assert later[: len(earlier)] == earlier
