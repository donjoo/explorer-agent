import json, os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=os.environ["GROQ_API_KEY"], timeout=60)
resp = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[{"role": "user", "content": "In one sentence, what is 17 * 23?"}],
)
print(json.dumps(resp.choices[0].message.model_dump(), indent=2))
print('..')
print(json.dumps(resp.usage.model_dump(), indent=2))

