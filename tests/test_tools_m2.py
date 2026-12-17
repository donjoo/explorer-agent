from typing import Literal

import pytest
from pydantic import BaseModel

from agentlib.tools import ToolRegistry, tool

# Tools are built inside each test (not at import time), so a missing
# implementation fails the test instead of breaking collection.


def make_read_file(calls=None, **tool_kwargs):
    def read_file(path: str, start: int = 1, end: int | None = None) -> str:
        """Read lines start..end of a file in the repo.

        Longer explanation that must not end up in the description.
        """
        if calls is not None:
            calls.append((path, start, end))
        return f"{path}:{start}-{end}"

    return tool(**tool_kwargs)(read_file) if tool_kwargs else tool(read_file)


def make_fn(name, annotations, doc="Probe tool.", defaults=None):
    """A plain function whose annotations, docstring and defaults are set by hand.

    It takes one parameter `x` when `annotations` names it, otherwise none.
    """
    if "x" in annotations:
        def fn(x):
            return "ok"
    else:
        def fn():
            return "ok"

    fn.__name__ = fn.__qualname__ = name
    fn.__annotations__ = annotations
    fn.__doc__ = doc
    if defaults is not None:
        fn.__defaults__ = defaults
    return fn


def schema_of(t) -> dict:
    [schema] = ToolRegistry([t]).schemas()
    return schema


def find_keys(obj, key):
    if isinstance(obj, dict):
        return (key in obj) + sum(find_keys(v, key) for v in obj.values())
    if isinstance(obj, list):
        return sum(find_keys(v, key) for v in obj)
    return 0


def json_types(prop: dict) -> set:
    """The JSON "type" values of a property, looking inside anyOf as well."""
    types = {prop["type"]} if "type" in prop else set()
    for option in prop.get("anyOf", []):
        if "type" in option:
            types.add(option["type"])
    return types


# --- schema ------------------------------------------------------------------


def test_schema_required_and_optional():
    schema = schema_of(make_read_file())

    assert schema["type"] == "function"
    fn = schema["function"]
    assert fn["name"] == "read_file"
    assert fn["description"] == "Read lines start..end of a file in the repo."
    params = fn["parameters"]
    assert params["type"] == "object"
    assert params["required"] == ["path"]
    assert set(params["properties"]) == {"path", "start", "end"}


def test_schema_has_no_title_keys():
    assert find_keys(schema_of(make_read_file()), "title") == 0


def _check_str(p):
    assert json_types(p) == {"string"}


def _check_int(p):
    assert json_types(p) == {"integer"}


def _check_float(p):
    assert json_types(p) == {"number"}


def _check_bool(p):
    assert json_types(p) == {"boolean"}


def _check_list_str(p):
    assert p["type"] == "array"
    assert p["items"]["type"] == "string"


def _check_literal(p):
    assert set(p["enum"]) == {"a", "b"}


def _check_optional_int(p):
    assert "integer" in json_types(p)


@pytest.mark.parametrize(
    ("annotation", "defaults", "check", "required"),
    [
        (str, None, _check_str, True),
        (int, None, _check_int, True),
        (float, None, _check_float, True),
        (bool, None, _check_bool, True),
        (list[str], None, _check_list_str, True),
        (Literal["a", "b"], None, _check_literal, True),
        (int | None, (None,), _check_optional_int, False),
    ],
    ids=["str", "int", "float", "bool", "list[str]", "Literal", "X | None"],
)
def test_schema_types(annotation, defaults, check, required):
    fn = make_fn("probe", {"x": annotation, "return": str}, defaults=defaults)
    params = schema_of(tool(fn))["function"]["parameters"]

    check(params["properties"]["x"])
    assert ("x" in params.get("required", [])) is required
    assert find_keys(params, "title") == 0


# --- validation --------------------------------------------------------------


class Span(BaseModel):
    start_line: int
    end_line: int


def test_pydantic_model_parameter():
    received = []

    def show_span(span: Span) -> str:
        """Show a span."""
        received.append(span)
        return "ok"

    registry = ToolRegistry([tool(show_span)])

    assert registry.execute("show_span", '{"span": {"start_line": 1, "end_line": 5}}') == "ok"
    assert len(received) == 1
    assert isinstance(received[0], Span)
    assert received[0] == Span(start_line=1, end_line=5)

    result = registry.execute("show_span", '{"span": {"start_line": "abc", "end_line": 5}}')
    assert result.startswith("Error: invalid arguments for show_span")
    assert "start_line" in result
    assert len(received) == 1


def test_invalid_argument_names_the_field():
    calls = []
    registry = ToolRegistry([make_read_file(calls)])

    missing = registry.execute("read_file", "{}")
    assert missing.startswith("Error: invalid arguments for read_file")
    assert "path" in missing

    wrong_type = registry.execute("read_file", '{"path": "a.py", "start": "abc"}')
    assert wrong_type.startswith("Error: invalid arguments for read_file")
    assert "start" in wrong_type

    assert calls == []


def test_bad_json_unknown_tool_and_tool_exception_all_return_error_strings():
    def boom() -> str:
        """Always fails."""
        raise RuntimeError("kaboom")

    registry = ToolRegistry([make_read_file(), tool(boom)])

    results = [
        registry.execute("read_file", "{not json"),
        registry.execute("read_file", "[]"),
        registry.execute("nope", "{}"),
        registry.execute("boom", "{}"),
    ]
    for result in results:
        assert isinstance(result, str)
        assert result.startswith("Error:"), result


# --- output limit ------------------------------------------------------------


def test_long_output_is_truncated_with_marker():
    text = "0123456789" * 500  # 5000 chars

    @tool(max_chars=100)
    def big() -> str:
        """Return a lot of text."""
        return text

    result = ToolRegistry([big]).execute("big", "{}")
    assert result.startswith(text[:100])
    assert result.endswith("[truncated: 5000 chars, showing first 100]")
    assert len(result) < 200

    default_text = "x" * 9000

    @tool
    def bigger() -> str:
        """Return even more text."""
        return default_text

    result = ToolRegistry([bigger]).execute("bigger", "{}")
    assert result.startswith("x" * 8000)
    assert result.endswith("[truncated: 9000 chars, showing first 8000]")
    assert len(result) < 8100


# --- registry ----------------------------------------------------------------


def test_registry_rejects_duplicate_names():
    first = make_fn("dup", {"return": str}, doc="First.")
    second = make_fn("dup", {"return": str}, doc="Second.")

    with pytest.raises(ValueError):
        ToolRegistry([tool(first), tool(second)])
