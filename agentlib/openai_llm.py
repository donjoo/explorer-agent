import os

from openai import OpenAI

from agentlib.llm import LLMResponse, ToolCall, Usage


class OpenAICompatLLM:
    def __init__(self, model: str, base_url: str = "https://api.groq.com/openai/v1",
                 api_key: str | None = None, timeout: float = 60):
        self.model = model
        self.client = OpenAI(base_url=base_url,
                             api_key=api_key or os.environ["GROQ_API_KEY"],
                             timeout=timeout)

    def complete(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        resp = self.client.chat.completions.create(
            model=self.model, messages=messages, tools=tools or None)
        msg = resp.choices[0].message
        tool_calls = [ToolCall(id=tc.id, name=tc.function.name, arguments=tc.function.arguments)
                      for tc in (msg.tool_calls or [])]
        u = resp.usage
        details = getattr(u, "prompt_tokens_details", None)
        usage = Usage(prompt_tokens=u.prompt_tokens if u else 0,
                      completion_tokens=u.completion_tokens if u else 0,
                      cached_tokens=(getattr(details, "cached_tokens", 0) or 0) if details else 0)
        return LLMResponse(message=msg.model_dump(exclude_none=True),
                           tool_calls=tool_calls, usage=usage)

