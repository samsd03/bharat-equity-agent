import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llm.client import call_llm, validate_prompt
from llm.config import FALLBACK_ORDER, PROVIDERS
from src.retrieval.prompts import build_rag_messages
from src.retrieval.search import search_chunks


st.set_page_config(page_title="Indian Filings RAG", page_icon="IN", layout="wide")
st.title("Indian Filings RAG")
st.caption("Chat interface foundation for the LLM, RAG and agent features")
st.warning(
    "Demo only: answers are based on loaded annual reports and are not investment advice.",
    icon="!",
)

with st.sidebar:
    st.header("Model settings")
    tier = st.radio("Model tier", ["fast", "strong"], index=0)
    company = st.selectbox(
        "Company filter",
        ["All companies", "hdfc", "icici", "infosys", "reliance", "tcs"],
    )
    result_count = st.slider("Retrieved chunks", 1, 10, 5)

    st.subheader("Provider fallback")
    for provider_name in FALLBACK_ORDER:
        provider = PROVIDERS[provider_name]
        model = provider["models"][tier]
        st.write(f"**{provider_name.title()}**: `{model}`")

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

with st.expander("How this interface uses the LLM"):
    st.write(
        "Your prompt is sent through `call_llm`. "
        "The app tries Groq first and falls back to Gemini if Groq fails."
    )

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Ask a question...")
if prompt:
    try:
        prompt = validate_prompt(prompt)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                matches = search_chunks(
                    prompt,
                    company=None if company == "All companies" else company,
                    limit=result_count,
                )
                context = "\n\n".join(
                    f"[Source: {match['company']} - {match['source_file']} - "
                    f"page {match['page_number']}]\n{match['text']}"
                    for match in matches
                )
                answer = call_llm(
                    build_rag_messages(prompt, context),
                    tier=tier,
                )
            except RuntimeError as exc:
                answer = f"Could not complete the request: {exc}"

            st.markdown(answer)
            if "matches" in locals():
                st.subheader("Sources")
                for match in matches:
                    st.caption(
                        f"{match['company']} | {match['source_file']} | "
                        f"page {match['page_number']}"
                    )

    st.session_state.messages.append({"role": "assistant", "content": answer})
