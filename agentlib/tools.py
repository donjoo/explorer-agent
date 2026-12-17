"""The @tool decorator and ToolRegistry.

A tool is a typed Python function. Its signature becomes a Pydantic model, which
gives both the JSON schema sent to the model and the validation of the model's
arguments. ToolRegistry.execute never raises: every failure is an "Error: ..." string.
"""

import inspect
import json
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict, ValidationError, create_model

DEFAULT_MAX_CHARS = 8000
MAX_REPORTED_ERRORS = 3


class Tool:
    """A function plus its argument model, schema and output limit."""

    def __init__(self, fn: Callable[..., Any], *, max_chars: int = DEFAULT_MAX_CHARS,
                 name: str | None = None):
        self.fn = fn
        self.name = name or fn.__name__
        self.max_chars = max_chars
        self.description = _first_doc_line(fn)
        self.params = _parameters(fn)
        self.model = _args_model(self.name, self.params)

    def __call__(self, *args, **kwargs):
        """Calling the decorated function directly still works."""
        return self.fn(*args, **kwargs)

    def __repr__(self) -> str:
        return f"<Tool {self.name}>"

    def schema(self) -> dict:
        parameters = _clean_schema(self.model.model_json_schema())
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters,
            },
        }

    def run(self, arguments: str) -> str:
        """Parse, validate, call, limit. Never raises."""
        try:
            args = json.loads(arguments) if arguments and arguments.strip() else {}
        except json.JSONDecodeError as e:
            return f"Error: invalid JSON arguments for {self.name}: {e.msg}"
        if not isinstance(args, dict):
            return (f"Error: invalid arguments for {self.name}: "
                    f"expected a JSON object, got {type(args).__name__}")

        try:
            validated = self.model.model_validate(args)
        except ValidationError as e:
            return f"Error: invalid arguments for {self.name}: {_format_errors(e)}"

        # getattr, not model_dump: a Pydantic-model parameter stays a model instance.
        kwargs = {p: getattr(validated, p) for p in self.params}
        try:
            result = self.fn(**kwargs)
        except Exception as e:
            return f"Error: {self.name} raised {type(e).__name__}: {e}"

        return _limit(result if isinstance(result, str) else str(result), self.max_chars)


def tool(fn: Callable[..., Any] | None = None, *, max_chars: int = DEFAULT_MAX_CHARS):
    """Turn a typed function into a tool. Works as @tool and @tool(max_chars=100)."""
    if fn is not None:
        return Tool(fn, max_chars=max_chars)
    return lambda f: Tool(f, max_chars=max_chars)


class ToolRegistry:
    def __init__(self, tools: list):
        self._tools: dict[str, Tool] = {}
        for t in tools:
            t = t if isinstance(t, Tool) else Tool(t)
            if t.name in self._tools:
                raise ValueError(f"duplicate tool name: {t.name!r}")
            self._tools[t.name] = t

    @classmethod
    def from_mapping(cls, tools: dict[str, Callable[..., Any]]) -> "ToolRegistry":
        """Build a registry from {name: callable}, naming each tool by its key."""
        built = []
        for name, t in tools.items():
            if not isinstance(t, Tool):
                t = Tool(t, name=name) 
            elif t.name != name:
                t = Tool(t.fn, max_chars=t.max_chars, name=name)
            built.append(t)
        return cls(built)

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict]:
        """OpenAI-format tool definitions, one per tool."""
        return [t.schema() for t in self._tools.values()]

    def execute(self, name: str, arguments: str) -> str:
        """Validate the JSON arguments and run the tool. Always returns a str, never raises."""
        t = self._tools.get(name)
        if t is None:
            available = ", ".join(self._tools) or "none"
            return f"Error: unknown tool {name!r}. Available tools: {available}"
        try:
            return t.run(arguments)
        except Exception as e:  # belt and braces: execute must never raise
            return f"Error: {name} failed: {type(e).__name__}: {e}"


# --- helpers -------------------------------------------------------------------


def _first_doc_line(fn: Callable[..., Any]) -> str:
    doc = inspect.getdoc(fn) or ""
    return doc.splitlines()[0].strip() if doc else ""


def _parameters(fn: Callable[..., Any]) -> dict[str, tuple[Any, Any]]:
    """{name: (annotation, default)} for the function's named parameters."""
    params = {}
    for p in inspect.signature(fn).parameters.values():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue  # *args / **kwargs cannot be described in a schema
        annotation = Any if p.annotation is inspect.Parameter.empty else p.annotation
        default = ... if p.default is inspect.Parameter.empty else p.default
        params[p.name] = (annotation, default)
    return params


def _args_model(name: str, params: dict[str, tuple[Any, Any]]) -> type[BaseModel]:
    # extra="forbid": an argument the tool does not take is reported, not silently dropped.
    return create_model(f"{name}_args", __config__=ConfigDict(extra="forbid"), **params)


def _clean_schema(schema: dict) -> dict:
    """Inline $defs references and drop Pydantic's title keys."""
    defs = schema.pop("$defs", {})

    def walk(node: Any, in_properties: bool = False, seen: frozenset = frozenset()) -> Any:
        if isinstance(node, list):
            return [walk(v, seen=seen) for v in node]
        if not isinstance(node, dict):
            return node
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            key = ref.removeprefix("#/$defs/")
            if key in defs and key not in seen:
                extra = {k: v for k, v in node.items() if k != "$ref"}
                return walk({**defs[key], **extra}, seen=seen | {key})
        out = {}
        for k, v in node.items():
            if in_properties:  # keys here are parameter names, even one called "title"
                out[k] = walk(v, seen=seen)
            elif k == "title" and isinstance(v, str):
                continue
            else:
                out[k] = walk(v, in_properties=(k == "properties"), seen=seen)
        return out

    cleaned = walk(schema)
    if any(_has_ref(cleaned)):  # recursive model: keep the defs it still needs
        cleaned["$defs"] = walk(defs)
    return cleaned


def _has_ref(node: Any):
    if isinstance(node, dict):
        if "$ref" in node:
            yield True
        for v in node.values():
            yield from _has_ref(v)
    elif isinstance(node, list):
        for v in node:
            yield from _has_ref(v)


def _format_errors(e: ValidationError) -> str:
    errors = e.errors(include_url=False)
    parts = []
    for err in errors[:MAX_REPORTED_ERRORS]:
        field = ".".join(str(loc) for loc in err["loc"]) or "arguments"
        parts.append(f"{field}: {err['msg']}")
    if len(errors) > MAX_REPORTED_ERRORS:
        parts.append(f"(+{len(errors) - MAX_REPORTED_ERRORS} more)")
    return "; ".join(parts)


def _limit(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}\n[truncated: {len(text)} chars, showing first {max_chars}]"
