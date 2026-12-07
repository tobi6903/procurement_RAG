"""Streamlit interface:  streamlit run app.py"""
import threading

import requests
import streamlit as st

from rag import config
from rag.generate import answer, label
from rag.retrieve import Retriever

st.set_page_config(page_title="Procurement Assistant", page_icon="📘")


@st.cache_resource(show_spinner="Loading models and index ...")
def load_retriever():
    """Loaded once and shared: local Qdrant allows only one client on the index folder."""
    return Retriever(), threading.Lock()


def md(text):
    return text.replace("$", "\\$")  # otherwise Streamlit reads $...$ as a formula


def show(turn):
    with st.chat_message("user"):
        st.markdown(md(turn["question"]))
    with st.chat_message("assistant"):
        result = turn["result"]
        if result["answerable"]:
            st.markdown(md(result["answer"]))
            if result["corrected"]:
                moves = dict.fromkeys(f"moved {old} to [{new}]" for old, new in result["corrected"])
                st.caption("Citation check: " + "; ".join(moves))
            st.markdown("**Sources**")
            for n, chunk in result["sources"]:
                with st.expander(f"[{n}] {label(chunk)}"):
                    st.text(chunk["text"])
        else:
            st.warning(result["answer"])
        with st.expander("All retrieved chunks"):
            for n, (chunk, score) in enumerate(turn["hits"], 1):
                st.markdown(f"**[{n}]** {label(chunk)} · score {score:.2f}")
                st.text(chunk["text"])


st.title("📘 Procurement Assistant")
st.caption("Answers come only from the indexed documents, with citations.")

if not config.CHUNKS_FILE.exists():
    st.error("No index found. Run `python -m rag ingest` first.")
    st.stop()

retriever, lock = load_retriever()
history = st.session_state.setdefault("history", [])

with st.sidebar:
    st.subheader("Settings")
    st.write(f"Model: `{config.LLM_MODEL}`")
    st.write(f"Chunks indexed: {len(retriever.chunks)}")
    st.write(f"Chunks sent to the model: {config.TOP_K}")
    st.caption("Each question uses one Gemini request and is answered on its own, "
               "without memory of earlier questions.")
    if st.button("Clear chat"):
        history.clear()

for turn in history:
    show(turn)

question = st.chat_input("Ask about the procurement manual")
if question:
    try:
        with st.spinner("Searching and answering ..."):
            with lock:
                hits = retriever.search(question)
            turn = {"question": question, "hits": hits, "result": answer(question, hits)}
    except (RuntimeError, requests.RequestException) as error:
        if "429" in str(error):
            st.error("Gemini free-tier limit reached. Wait a minute and ask again.")
        else:
            st.error(f"Could not get an answer: {error}")
    else:
        history.append(turn)
        show(turn)
