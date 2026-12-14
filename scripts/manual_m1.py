from dotenv import load_dotenv

from agentlib.agent import Agent
from agentlib.openai_llm import OpenAICompatLLM

load_dotenv()


def add(a: float, b: float) -> str:
    return str(a + b)


ADD_SCHEMA = {
    "type": "function",
    "function": {
        "name": "add",
        "description": "Add two numbers",
        "parameters": {
            "type": "object",
            "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
            "required": ["a", "b"],
        },
    },
}

llm = OpenAICompatLLM(model="openai/gpt-oss-120b")
agent = Agent(llm, {"add": add}, "Use the add tool to add two numbers.",
              max_steps=5, tool_schemas=[ADD_SCHEMA])
result = agent.run("Add 3 and 5. Use the tool.")

print(result)
for m in agent.transcript:
    print(m)
