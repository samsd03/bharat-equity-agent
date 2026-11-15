PROVIDERS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "models": {
            "fast": "openai/gpt-oss-20b",
            "strong": "openai/gpt-oss-120b",
        },
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GEMINI_API_KEY",
        "models": {
            "fast": "gemini-3.5-flash-lite",
            "strong": "gemini-3.6-flash",
        },
    },
}
FALLBACK_ORDER = ["groq", "gemini"]