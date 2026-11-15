PROVIDERS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "models": {
            "fast": "openai/gpt-oss-20b",
            "strong": "openai/gpt-oss-120b",
        },
    },
}
FALLBACK_ORDER = ["groq"]  # add "gemini", "ollama" later
