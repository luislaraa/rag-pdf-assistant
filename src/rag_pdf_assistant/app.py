"""Streamlit front end. Run with: ``streamlit run src/rag_pdf_assistant/app.py``."""

from __future__ import annotations

import streamlit as st

from rag_pdf_assistant.config import Settings
from rag_pdf_assistant.generate import RAGPipeline, build_pipeline
from rag_pdf_assistant.llm import MissingCredentialsError


@st.cache_resource(show_spinner="Loading index and models...")
def get_pipeline() -> RAGPipeline:
    return build_pipeline(Settings.from_env())


def render_sources(sources) -> None:
    with st.expander(f"Sources ({len(sources)})"):
        for i, src in enumerate(sources, start=1):
            distance = f" (distance {src.distance:.3f})" if src.distance is not None else ""
            st.markdown(f"**[{i}] Page {src.page} - {src.source}**{distance}")
            st.caption(src.snippet[:400] + ("..." if len(src.snippet) > 400 else ""))


def show_chat(pipeline: RAGPipeline) -> None:
    st.title("Chat with your PDF")
    history: list[dict] = st.session_state.setdefault("history", [])
    for turn in history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn.get("sources"):
                render_sources(turn["sources"])

    if question := st.chat_input("Ask a question about the document"):
        history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"), st.spinner("Retrieving and generating..."):
            result = pipeline.ask(question)
            st.markdown(result.answer)
            render_sources(result.sources)
        history.append({"role": "assistant", "content": result.answer, "sources": result.sources})


def show_quiz(pipeline: RAGPipeline) -> None:
    st.title("Self-assessment quiz")
    st.write("Multiple-choice questions generated from random chunks of the document.")
    n = st.slider("Number of questions", 1, 10, 5)
    if st.button("Generate quiz"):
        with st.spinner("Writing questions..."):
            st.session_state["quiz"] = pipeline.quiz(n)
    quiz = st.session_state.get("quiz")
    if quiz == []:
        st.warning("The model did not return a valid quiz. Try again.")
    for i, q in enumerate(quiz or [], start=1):
        choice = st.radio(f"{i}. {q.question}", q.options, index=None, key=f"q{i}")
        if choice is not None:
            if choice == q.answer:
                st.success("Correct")
            else:
                st.error(f"Incorrect. Answer: {q.answer}")


def main() -> None:
    st.set_page_config(page_title="RAG PDF Assistant", layout="centered")
    settings = Settings.from_env()
    st.sidebar.markdown(
        f"**Document:** `{settings.pdf_path.name}`  \n"
        f"**LLM:** `{settings.llm_provider}`  \n"
        f"**Top-k:** {settings.top_k}"
    )
    page = st.sidebar.radio("Go to", ["Chat", "Quiz"])
    try:
        pipeline = get_pipeline()
    except (FileNotFoundError, MissingCredentialsError, ValueError) as exc:
        st.error(str(exc))
        st.info("See the README quickstart: download a sample PDF, ingest it, set an API key.")
        st.stop()
    if page == "Chat":
        show_chat(pipeline)
    else:
        show_quiz(pipeline)


main()
