from llm.client import call_llm
print(call_llm([{"role": "user", "content": "Say hello in one line."}]))
