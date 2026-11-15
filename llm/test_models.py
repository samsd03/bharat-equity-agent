import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
G = "https://generativelanguage.googleapis.com/v1beta/openai/"
TESTS = [
    (G, "GEMINI_API_KEY", "gemini-3.8-flash"),
    (G, "GEMINI_API_KEY", "gemini-3.7-flash"),
    (G, "GEMINI_API_KEY", "gemini-3.6-flash"),
    (G, "GEMINI_API_KEY", "gemini-3.5-flash"),
    (G, "GEMINI_API_KEY", "gemini-3.1-flash-lite"),
    (G, "GEMINI_API_KEY", "gemini-3.5-flash-lite"),
]
for base, key_env, model in TESTS:
    try:
        c = OpenAI(base_url=base, api_key=os.environ[key_env], timeout=30, max_retries=0)
        r = c.chat.completions.create(
            model=model, messages=[{"role": "user", "content": "Say hi."}])
        print("OK  ", model, "->", (r.choices[0].message.content or "")[:40])
    except Exception as e:
        print("FAIL", model, "->", str(e)[:150])