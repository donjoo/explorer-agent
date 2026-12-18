"""Context management: build the smaller view of the transcript that the model sees.

The transcript itself is never mutated; strategies return new lists.
"""

import json
from typing import Protocol

# Strategy A replaces old tool results with this. The model reads it, so it says
# what was cleared and what to do about it.
CLEARED_PLACEHOLDER = "[cleared: {tool} result, {chars} chars. Call the tool again if you need it]"


def estimate_tokens(messages: list[dict]) -> int:
    """Rough offline token count: about 4 characters per token of the JSON form."""
    return len(json.dumps(messages)) // 4


class Strategy(Protocol):
    def apply(self, messages: list[dict], budget: int) -> list[dict]: ...


class ClearOldToolResults:
    """Strategy A: past trigger_ratio * budget, clear every tool result but the last keep_last."""

    def __init__(self, keep_last: int = 3, trigger_ratio: float = 0.6):
        self.keep_last = keep_last
        self.trigger_ratio = trigger_ratio

    def apply(self, messages: list[dict], budget: int) -> list[dict]:
        # Below the threshold, change nothing: an unchanged prefix keeps prompt caching working.
        if estimate_tokens(messages) <= self.trigger_ratio * budget:
            return list(messages)

        # The tool name lives on the assistant message that made the call, not on the tool result.
        tool_names = {
            call["id"]: call.get("function", {}).get("name", "tool")
            for m in messages
            if m.get("role") == "assistant"
            for call in m.get("tool_calls") or []
        }

        tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
        # Slice by count, not [:-keep_last]: with keep_last=0 that slice would be empty.
        to_clear = set(tool_indices[: max(0, len(tool_indices) - self.keep_last)])

        view = []
        for i, m in enumerate(messages):
            if i in to_clear:
                # A new dict, so the caller's message is never modified.
                m = {
                    **m,
                    "content": CLEARED_PLACEHOLDER.format(
                        tool=tool_names.get(m.get("tool_call_id"), "tool"),
                        chars=len(m.get("content") or ""),
                    ),
                }
            view.append(m)
        return view


class PinnedWindow:
    """Strategy B: over budget, keep system, first user, and the last keep_turns turns."""

    def __init__(self, keep_turns: int = 6):
        self.keep_turns = keep_turns

    def apply(self, messages: list[dict], budget: int) -> list[dict]:
        if estimate_tokens(messages) <= budget:
            return list(messages)

        # Pinned head: everything up to and including the first user message (system + question).
        first_user = next((i for i, m in enumerate(messages) if m.get("role") == "user"), None)
        if first_user is None:
            return list(messages)
        head, rest = messages[: first_user + 1], messages[first_user + 1:]

        turns = _split_turns(rest)
        kept = turns[-self.keep_turns:] if self.keep_turns > 0 else []
        # Still over budget: drop the oldest turns, but always keep the last one.
        while len(kept) > 1 and estimate_tokens(head + _flatten(kept)) > budget:
            kept = kept[1:]
        return head + _flatten(kept)


def _split_turns(messages: list[dict]) -> list[list[dict]]:
    """Group messages into turns: a user or assistant message plus the tool replies after it.

    Cutting only between turns keeps every assistant tool_calls message with all its tool
    replies. Tool messages with no turn before them are orphans and are dropped, so a
    window never starts with a tool message.
    """
    turns: list[list[dict]] = []
    for m in messages:
        if m.get("role") == "tool":
            if turns:
                turns[-1].append(m)
        else:
            turns.append([m])
    return turns


def _flatten(turns: list[list[dict]]) -> list[dict]:
    return [m for turn in turns for m in turn]


class ContextManager:
    """Applies strategies in order. After each build, last_stats holds tokens_before and tokens_after."""

    def __init__(self, strategies: list[Strategy], budget: int):
        self.strategies = strategies
        self.budget = budget
        self.last_stats: dict[str, int] = {}

    def build(self, transcript: list[dict]) -> list[dict]:
        view = list(transcript)
        for strategy in self.strategies:
            view = strategy.apply(view, self.budget)
        self.last_stats = {
            "tokens_before": estimate_tokens(transcript),
            "tokens_after": estimate_tokens(view),
        }
        return view
