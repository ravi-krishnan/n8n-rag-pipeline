"""
Minimal chat UI. Run with: streamlit run app_streamlit.py
Talks only to the FastAPI backend (main.py) over HTTP — holds no RAG logic itself.
"""
import requests
import streamlit as st

from utils import config

st.set_page_config(page_title="Local RAG Assistant", page_icon="📄")
st.title("Baseline RAG")
st.caption(f"Collection: `{config.COLLECTION_NAME}` · Backend: {config.BACKEND_URL}")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption("Sources: " + ", ".join(msg["sources"]))

question = st.chat_input("Ask something about your documents...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                resp = requests.post(f"{config.BACKEND_URL}/ask", json={"question": question}, timeout=180)
                resp.raise_for_status()
                data = resp.json()
                answer = data["answer"]
                sources = data.get("sources", [])
            except requests.RequestException as e:
                answer = f"⚠️ Could not reach the backend: {e}"
                sources = []

        st.markdown(answer)
        if sources:
            st.caption("Sources: " + ", ".join(sources))

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})