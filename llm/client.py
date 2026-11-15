import os, time
from dotenv import load_dotenv
from openai import OpenAI
from llm.config import PROVIDERS, FALLBACK_ORDER

load_dotenv()

def call_llm(messages, tier="fast", max_retries=1, timeout=30):
    last_error = None
    for name in FALLBACK_ORDER:
        cfg = PROVIDERS[name]
        model = cfg["models"][tier]
        client = OpenAI(
            base_url=cfg["base_url"],
            api_key=os.environ[cfg["key_env"]],
            timeout=timeout,
            max_retries=0,  # we handle retries ourselves
        )
        for attempt in range(max_retries + 1):
            try:
                resp = client.chat.completions.create(model=model, messages=messages)
                return resp.choices[0].message.content
            except Exception as e:
                last_error = f"{name}/{model}: {e}"
                print("FAILED:", last_error)
                time.sleep(2 ** attempt)
    raise RuntimeError(f"All providers failed: {last_error}")