import copy

import pytest

from agentlib.context import ClearOldToolResults, ContextManager, PinnedWindow, estimate_tokens
from tests.helpers import make_transcript

BUDGETS = [200, 500, 1000, 2000, 5000, 50000]

# Factories, so every test gets fresh strategy instances.
STRATEGY_SETS = {
    "A": lambda: [ClearOldToolResults()],
    "B": lambda: [PinnedWindow()],
    "A+B": lambda: [ClearOldToolResults(), PinnedWindow()],
}


def _is_turn_start(message: dict) -> bool:
    return message["role"] in ("user", "assistant")


def _last_turn(messages: list[dict]) -> list[dict]:
    """The messages from the last user or assistant message to the end."""
    start = max(i for i, m in enumerate(messages) if _is_turn_start(m))
    return messages[start:]


@pytest.mark.parametrize("budget", [500, 4000, 50000])
@pytest.mark.parametrize("name", [*STRATEGY_SETS, "none"])
def test_build_does_not_mutate_transcript(name, budget):
    transcript = make_transcript(20, 2000)
    before = copy.deepcopy(transcript)
    strategies = STRATEGY_SETS[name]() if name != "none" else []

    ContextManager(strategies, budget).build(transcript)

    assert transcript == before


@pytest.mark.parametrize("budget", BUDGETS)
@pytest.mark.parametrize("name", STRATEGY_SETS)
def test_tool_call_pairs_stay_intact(name, budget):
    view = ContextManager(STRATEGY_SETS[name](), budget).build(make_transcript(20, 2000))

    call_ids = [tc["id"] for m in view if m["role"] == "assistant" for tc in m.get("tool_calls", [])]
    result_ids = [m["tool_call_id"] for m in view if m["role"] == "tool"]

    for call_id in call_ids:
        assert result_ids.count(call_id) == 1, f"tool call {call_id} has {result_ids.count(call_id)} results"
    for result_id in result_ids:
        assert result_id in call_ids, f"tool result {result_id} has no matching tool call"


@pytest.mark.parametrize("budget", BUDGETS)
@pytest.mark.parametrize("name", STRATEGY_SETS)
def test_system_and_first_user_always_kept(name, budget):
    transcript = make_transcript(20, 2000)

    view = ContextManager(STRATEGY_SETS[name](), budget).build(transcript)

    assert view[0] == transcript[0]
    assert view[1] == transcript[1]


def test_clearing_keeps_last_k_results_and_tool_call_ids():
    keep_last = 3
    transcript = make_transcript(10, 2000)
    # Big enough to pass 0.6 * budget, so A fires; no B, so nothing is dropped.
    budget = estimate_tokens(transcript) // 2

    view = ContextManager([ClearOldToolResults(keep_last=keep_last)], budget).build(transcript)

    original_tools = [m for m in transcript if m["role"] == "tool"]
    view_tools = [m for m in view if m["role"] == "tool"]
    assert len(view_tools) == len(original_tools)

    for original, cleared in zip(original_tools[:-keep_last], view_tools[:-keep_last]):
        assert cleared["role"] == "tool"
        assert cleared["tool_call_id"] == original["tool_call_id"]
        assert cleared["content"] != original["content"]
        assert "read_file" in cleared["content"]
        assert str(len(original["content"])) in cleared["content"]

    for original, kept in zip(original_tools[-keep_last:], view_tools[-keep_last:]):
        assert kept == original


def test_a_does_nothing_below_threshold():
    transcript = make_transcript(5, 200)
    budget = estimate_tokens(transcript) * 10  # far below 0.6 * budget

    view = ContextManager([ClearOldToolResults()], budget).build(transcript)

    assert view == transcript


@pytest.mark.parametrize("budget", BUDGETS)
@pytest.mark.parametrize("name", ["B", "A+B"])
def test_window_never_starts_with_tool_message(name, budget):
    # Mid-run view: ends on a tool result, as the agent sees it before the next model call.
    transcript = make_transcript(20, 2000)[:-1]

    view = ContextManager(STRATEGY_SETS[name](), budget).build(transcript)

    if len(view) > 2:
        assert view[2]["role"] != "tool"


@pytest.mark.parametrize("budget", BUDGETS)
@pytest.mark.parametrize("finished", [True, False], ids=["finished", "mid_run"])
def test_view_is_within_budget_when_feasible(finished, budget):
    transcript = make_transcript(20, 2000)
    if not finished:
        transcript = transcript[:-1]
    minimum = transcript[:2] + _last_turn(transcript)
    if estimate_tokens(minimum) > budget:
        pytest.skip("system, first user and last turn alone exceed the budget")

    view = ContextManager(STRATEGY_SETS["A+B"](), budget).build(transcript)

    assert estimate_tokens(view) <= budget


def test_a_plus_b_flattens_growth():
    transcript = make_transcript(20, 2000)

    view = ContextManager(STRATEGY_SETS["A+B"](), 4000).build(transcript)

    assert estimate_tokens(view) < estimate_tokens(transcript) / 2


def test_agent_sends_managed_view_and_keeps_full_transcript():
    from agentlib.agent import Agent
    from agentlib.llm import FakeLLM
    from tests.helpers import scripted

    llm = FakeLLM([scripted(None, [("read_file", {"path": f"f{i}.py"})]) for i in range(10)] + [scripted("done")])
    context = ContextManager([ClearOldToolResults(keep_last=1), PinnedWindow()], budget=1000)
    agent = Agent(llm, {"read_file": lambda path: "y" * 2000}, "sys", max_steps=20, context=context)

    assert agent.run("q").status == "done"

    last_sent = llm.calls[-1]["messages"]
    assert estimate_tokens(last_sent) <= 1000
    assert estimate_tokens(agent.transcript) > 1000
    assert all(m["content"] == "y" * 2000 for m in agent.transcript if m["role"] == "tool")
    assert context.last_stats["tokens_before"] == estimate_tokens(agent.transcript[:-1])
    assert context.last_stats["tokens_after"] == estimate_tokens(last_sent)
