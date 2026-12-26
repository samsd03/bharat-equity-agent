def build_rag_messages(question: str, context: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "Answer using only the provided annual-report excerpts. Read all excerpts before "
                "deciding whether the answer is present. If an excerpt directly states the requested "
                "metric and value, answer with that value; do not abstain or claim it is missing. "
                "Preserve the reported units and distinguish standalone from consolidated figures. "
                "Do not convert units or combine figures unless the question explicitly asks for a "
                "calculation. If excerpts give different values for different reporting bases, state "
                "the distinction and answer the requested basis. Cite factual claims as "
                "[company, source file, page]. Only say the answer is not found when no excerpt "
                "directly supports it."
            ),
        },
        {
            "role": "user",
            "content": f"Question:\n{question}\n\nAnnual-report excerpts:\n{context}",
        },
    ]
