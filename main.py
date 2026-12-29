# import os
import time

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

from answer_generation import extract_citations, generate_answer, get_llm
from history_aware_generation import rewrite_query
from ingestion import PERSIST_DIRECTORY, ensure_vectorstore  # , ingest_file
from log import log_rag_interaction, setup_logger
from reranker import get_reranker, rerank_documents
from retrieval import get_hybrid_retriever, retrieve_documents

load_dotenv()

logger = setup_logger("StreamlitRAG")

st.set_page_config(page_title="Policy QA & Citation Assistant", layout="wide")
st.title("Policy QA & Citation Assistant")

@st.cache_resource
def load_vectorstore():
    return ensure_vectorstore()


@st.cache_resource
def load_llm():
    return get_llm()


@st.cache_resource
def load_reranker():
    return get_reranker(top_n=4)


@st.cache_resource
def load_hybrid_retriever(k_candidates: int):
    vectorstore = load_vectorstore()
    if vectorstore is None:
        return None
    return get_hybrid_retriever(vectorstore=vectorstore, k=k_candidates)


vectorstore = load_vectorstore()
llm = load_llm()

with st.sidebar:
    st.header("Pipeline & Documents")
    doc_count = vectorstore._collection.count() if vectorstore is not None else 0
    st.caption(f"Indexed chunks in `{PERSIST_DIRECTORY}`: **{doc_count}**")

    use_reranker = st.checkbox("Enable Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2)", value=True)

    # Optional: upload and index extra PDF/TXT files directly from the UI
    # uploaded_file = st.file_uploader("Add a PDF or TXT document", type=["pdf", "txt"])
    # if uploaded_file and st.button("Process & Index Document"):
    #     with st.spinner("Running ingestion.py on uploaded document..."):
    #         suffix = os.path.splitext(uploaded_file.name)[1].lower()
    #         with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
    #             tmp_file.write(uploaded_file.getvalue())
    #             tmp_path = tmp_file.name
    #         try:
    #             added, _ = ingest_file(
    #                 tmp_path,
    #                 display_source=os.path.join("docs", uploaded_file.name),
    #                 vectorstore=vectorstore,
    #             )
    #             load_vectorstore.clear()
    #             load_hybrid_retriever.clear()
    #             st.success(f"Added {added} chunks from `{uploaded_file.name}`!")
    #             st.rerun()
    #         except Exception as e:
    #             logger.exception("Document upload failed")
    #             st.error(f"Error processing file: {e}")
    #         finally:
    #             os.unlink(tmp_path)

    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("citations"):
            with st.expander("View Source Citations"):
                for idx, citation in enumerate(message["citations"], 1):
                    st.markdown(f"**Source {idx} — `{citation['location']}`**")
                    st.text(citation["snippet"])

if user_query := st.chat_input("Ask a question about your policy or company documents..."):
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        k_candidates = 10 if use_reranker else 5
        retriever = load_hybrid_retriever(k_candidates)
        if retriever is None:
            error_msg = "No indexed documents found. Run `python ingestion.py`."
            st.markdown(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg, "citations": []})
        else:
            with st.spinner("Running pipeline (history -> retrieval -> reranker -> answer)..."):
                chat_history = [
                    HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
                    for m in st.session_state.messages[:-1]
                ]

                # 1. History-aware query rewriting
                search_query = rewrite_query(user_query, chat_history, llm)

                # 2. Hybrid retrieval with relevance threshold
                retrieval_start = time.time()
                candidate_docs = retrieve_documents(
                    search_query,
                    retriever,
                    k=k_candidates,
                    vectorstore=vectorstore,
                )

                # 3. Cross-Encoder reranking + score filter
                if use_reranker and candidate_docs:
                    final_docs = rerank_documents(search_query, candidate_docs, load_reranker())
                else:
                    final_docs = candidate_docs[:5]
                retrieval_latency = time.time() - retrieval_start

                # 4. Grounded answer generation or deterministic refusal
                gen_start = time.time()
                answer = generate_answer(user_query, final_docs, llm, chat_history=chat_history)
                generation_latency = time.time() - gen_start
                citations = extract_citations(final_docs)

                st.markdown(answer)

                if citations:
                    with st.expander("View Source Citations"):
                        for idx, citation in enumerate(citations, 1):
                            st.markdown(f"**Source {idx} — `{citation['location']}`**")
                            st.text(citation["snippet"])

                log_rag_interaction(
                    logger,
                    user_query,
                    [c["location"] for c in citations],
                    retrieval_latency=retrieval_latency,
                    generation_latency=generation_latency,
                )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "citations": citations,
                })
