import os, time
from dotenv import load_dotenv
from openai import OpenAI
from llm.config import PROVIDERS, FALLBACK_ORDER

load_dotenv()

def call_llm(messages, tier="fast", max_retries=1):
    last_error = None
    for name in FALLBACK_ORDER:
        cfg = PROVIDERS[name]
        client = OpenAI(base_url=cfg["base_url"], api_key=os.environ[cfg["key_env"]])
        for attempt in range(max_retries + 1):
            try:
                resp = client.chat.completions.create(
                    model=cfg["models"][tier], messages=messages)
                return resp.choices[0].message.content
            except Exception as e:
                last_error = e
                time.sleep(2 ** attempt)
    raise RuntimeError(f"All providers failed: {last_error}")
