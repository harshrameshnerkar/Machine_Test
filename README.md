# Policy QA Citation — Local Hybrid RAG Pipeline

A completely local, privacy-preserving Retrieval-Augmented Generation (RAG) system for querying company policies and technical documents with verifiable file-and-page citations. Built with **LangChain**, **PyMuPDF + RapidOCR**, **HuggingFace Sentence Transformers**, **BM25 + ChromaDB** (Hybrid Search via Reciprocal Rank Fusion), **BAAI Cross-Encoder Reranking**, **Ollama (`qwen2.5:1.5b`)**, and **Streamlit**.

---

## Pipeline Architecture

     main.py (Streamlit Web UI)
        ingestion.py (load .txt/.pdf + RapidOCR fallback -> db/chroma_db)
        history_aware_generation.py (rewrite follow-up query via chat_history)
        retrieval.py (BM25 + Chroma Hybrid Search via EnsembleRetriever RRF)
        reranker.py (CrossEncoderReranker: BAAI/bge-reranker-base -> top 5)
        answer_generation.py (ChatOllama grounded answer + source/page citations)
        log.py (logs query, citations & latencies to logs/rag_app.log)



## Project Structure

| File | Purpose | How to Run |
| :--- | :--- | :--- |
| `main.py` | Streamlit Web UI entry point querying the pre-ingested `db/chroma_db` with chat history, reranker toggle, and expandable citations (optional UI upload is commented out) | `streamlit run main.py` |
| `ingestion.py` | Loads `.txt` (`utf-8-sig` / `autodetect_encoding`) and `.pdf` files (`PyMuPDFLoader` + `RapidOCR` fallback for scanned pages), chunks with `RecursiveCharacterTextSplitter`, embeds with `all-MiniLM-L6-v2`, and persists to `db/chroma_db` | `python ingestion.py` |
| `retrieval.py` | Standalone Hybrid Search CLI combining `BM25Retriever` (rebuilt from `db.get()`) + Chroma vector search via `EnsembleRetriever` (`weights=[0.4, 0.6]`) | `python retrieval.py` |
| `answer_generation.py` | Single-turn Hybrid RAG CLI generating grounded answers via `ChatOllama` (`qwen2.5:1.5b`) with `source` & `page` citations | `python answer_generation.py` |
| `history_aware_generation.py` | Multi-turn conversational Hybrid RAG CLI using `create_history_aware_retriever` and `MessagesPlaceholder("chat_history")` | `python history_aware_generation.py` |
| `reranker.py` | Two-stage Hybrid Search + Cross-Encoder Reranking CLI (`BAAI/bge-reranker-base` via `CrossEncoderReranker` + `ContextualCompressionRetriever`) | `python reranker.py` |
| `evaluation.py` | Evaluation suite computing **Hit Rate**, **MRR**, and average retrieval/generation latency over `EVAL_DATASET` | `python evaluation.py` (`--retrieval-only`, `--reranker`) |
| `log.py` | Dual console + rotating file logger (`logs/rag_app.log`, 5 MB max, 3 backups) | `python log.py` |

---

## Models Used

1. **Embedding Model (`sentence-transformers/all-MiniLM-L6-v2`):** Converts document chunks and search queries into dense vectors consistently across ingestion, retrieval, QA, reranking, and evaluation.
2. **Cross-Encoder Reranker (`BAAI/bge-reranker-base`):** Re-scores candidate chunks retrieved by Hybrid Search to filter out noisy matches before LLM generation.
3. **Chat LLM (`qwen2.5:1.5b` via Ollama):** Rewrites conversational follow-up queries and generates grounded answers strictly from the cited context.

---

## Setup & Quickstart

1. **Activate virtual environment and install dependencies:**
   ```powershell
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Ensure Ollama is running with `qwen2.5:1.5b` pulled:**
   ```powershell
   ollama pull qwen2.5:1.5b
   ```
3. **Ingest documents from `docs/` into `db/chroma_db`:**
   ```powershell
   python ingestion.py
   ```
4. **Launch the Streamlit UI (or run any CLI script):**
   ```powershell
   streamlit run main.py
   ```
5. **Run retrieval evaluation:**
   ```powershell
   python evaluation.py --retrieval-only --reranker

---

## References (Mapped by File & Section)

### Stack Overflow
- **`ingestion.py` — `load_documents` (`TextLoader` encoding & `autodetect_encoding`):** [Unable to read text data file using TextLoader from langchain.document_loaders](https://stackoverflow.com/questions/76600384/unable-to-read-text-data-file-using-textloader-from-langchain-document-loaders-l)
  *Why we use it:* Prevents Windows `cp1252` `UnicodeDecodeError` when loading UTF-8 `.txt` documents.
- **`ingestion.py` — `load_documents` (`DirectoryLoader` + `TextLoader` kwargs):** [LangChain TextLoader not functioning properly](https://stackoverflow.com/questions/77755329/langchain-textloader-not-functioning-properly)
  *Why we use it:* Combines separate `DirectoryLoader` instances so `.txt` and `.pdf` files each use their dedicated loader.
- **`ingestion.py` — `load_documents` (PDF page loading & metadata):** [How can I use langchain.document_loaders PyPDFLoader for PDF documents](https://stackoverflow.com/questions/76675978/how-can-i-use-langchain-document-loaders-pypdfloader-for-pdf-documents-uploade)
  *Why we use it:* Extracts PDF text page-by-page while keeping `source` and `page` metadata for citations.
- **`ingestion.py` — `_apply_ocr_to_empty_pages` (OCR fallback for scanned PDF pages via `pymupdf`):** [OCR a multipage PDF in Python](https://stackoverflow.com/questions/62429161/ocr-a-multipage-pdf-in-python)
  *Why we use it:* Renders scanned/image-only PDF pages with PyMuPDF so `RapidOCR` can extract text when digital text is absent.
- **`ingestion.py` — `load_documents` (Extracting text from PDFs for LangChain):** [LangChain model to extract key information from PDF](https://stackoverflow.com/questions/77810548/langchain-model-to-extract-key-information-from-pdf)
  *Why we use it:* Wraps extracted page text into LangChain `Document` objects ready for chunking and vector indexing.
- **`ingestion.py`, `retrieval.py`, `answer_generation.py`, `history_aware_generation.py`, `main.py` — Local embeddings (`HuggingFaceEmbeddings`):** [How to substitute `OpenAIEmbeddings` with `HuggingFaceEmbeddings` in LangChain](https://stackoverflow.com/questions/76647679/how-to-substitute-the-openaiembeddings-with-huggingface-on-langchain)
  *Why we use it:* Runs `all-MiniLM-L6-v2` embeddings locally to avoid OpenAI `429` billing/quota limits.
- **`retrieval.py`, `answer_generation.py`, `history_aware_generation.py`, `reranker.py`, `main.py` — Hybrid Search (`db.get()` + `BM25Retriever` + `EnsembleRetriever` RRF):** [BM25Retriever + ChromaDB hybrid search optimization using LangChain](https://stackoverflow.com/questions/79477745/bm25retriever-chromadb-hybrid-search-optimization-using-langchain)
  *Why we use it:* Rebuilds `BM25Retriever` from persisted Chroma chunks (`db.get()`) and fuses keyword + semantic search via Reciprocal Rank Fusion.
- **`retrieval.py`, `answer_generation.py`, `history_aware_generation.py`, `reranker.py`, `main.py` — Source & page citations (`doc.metadata`):** [Getting the source of information with LangChain](https://stackoverflow.com/questions/76369038/getting-the-source-of-information-with-langchain)
  *Why we use it:* Pulls exact source file paths and page numbers from retrieved chunks to display verifiable citations.
- **`history_aware_generation.py`, `main.py` — History-aware RAG (`create_history_aware_retriever` & `create_retrieval_chain`):** [LangChain RAG with history and citations](https://stackoverflow.com/questions/78411267/langchain-rag-with-history-and-citations)
  *Why we use it:* Reformulates follow-up questions that depend on `chat_history` into standalone search queries before retrieval.
- **`answer_generation.py`, `history_aware_generation.py` — `ChatOllama` / `ChatOpenAI` usage:** [Stack Overflow `langchain` frequent Q&A](https://stackoverflow.com/questions/tagged/langchain?tab=Frequent)
  *Why we use it:* Swaps `ChatOpenAI` for `ChatOllama` cleanly inside standard LangChain LCEL chains.
- **`main.py` — Streamlit chat state & `@st.cache_resource`:** [LangChain with ConversationBufferMemory in Streamlit application](https://stackoverflow.com/questions/76658904/langchain-with-conversationbuffermemory-in-streamlit-application-does-not-work)
  *Why we use it:* Prevents reloading heavy models and losing chat messages across Streamlit script reruns.
- **`log.py` — Console + rotating file logging (`RotatingFileHandler` + `StreamHandler`):** [RotatingFileHandler with console logging](https://stackoverflow.com/questions/53464104/rotatingfilehandler-with-console-logging), [How to use Python's RotatingFileHandler](https://stackoverflow.com/questions/40088496/how-to-use-pythons-rotatingfilehandler)
  *Why we use it:* Logs queries, citations, and latencies to both console and bounded rotating log files (`logs/rag_app.log`).

### Medium
- **`ingestion.py` — `load_documents` (Handling PDFs with images, tables, and scanned/multimodal content):** [RAG with Images and Tables: Enhancing Retrieval-Augmented Generation for Multimodal Content](https://medium.com/@ashwindevelops/rag-with-images-and-tables-enhancing-retrieval-augmented-generation-for-multimodal-content-a18da39571d5)
  *Why we use it:* Guides handling scanned/image-heavy PDFs cleanly alongside standard text documents.
- **`reranker.py`, `main.py` — Hybrid `EnsembleRetriever` + `HuggingFaceCrossEncoder` + `CrossEncoderReranker` + `ContextualCompressionRetriever`:** [A Practical Guide with Working Code for Building Retrieval-Augmented Systems](https://medium.com/@jhparmar/a-practical-guide-with-working-code-for-building-retrieval-augmented-systems-plus-a-look-at-the-96f679141aec)
  *Why we use it:* Combines broad hybrid retrieval (`k=10`) with joint query-document Cross-Encoder scoring (`top_n=5`).
- **`reranker.py` — Two-stage retrieval & reranking precision:** [The Critical Role of Rerankers in RAG](https://medium.com/@akanshak/the-critical-role-of-rerankers-in-rag-98309f52abe5)
  *Why we use it:* Filters out noisy keyword/vector candidates before passing context to the LLM.
- **`reranker.py` — Cross-encoder reranker architecture:** [RAG Series Part 10: Detailed Tour on Rerankers](https://medium.com/@hari.haran849/rag-series-part-10-detailed-tour-on-rerankers-671fa6804ff8)
  *Why we use it:* Explains trade-offs and setup for local Cross-Encoder reranking models like `BAAI/bge-reranker-base`.
- **`answer_generation.py` — Local RAG with LangChain & Ollama:** [Implement RAG with LangChain and Local Ollama Models](https://pierre-schwartz.medium.com/implement-rag-with-langchain-and-local-ollama-models-3212b168cc3c)
  *Why we use it:* Grounds answers completely locally using Ollama (`qwen2.5:1.5b`) and ChromaDB.
- **`history_aware_generation.py` — History-aware RAG & attribution:** [Building a RAG Pipeline with Source Attribution and History-Aware Chat Using LangChain and ChromaDB](https://medium.com/@smomoh96/building-a-rag-pipeline-with-source-attribution-and-history-aware-chat-using-langchain-and-chromadb-7ad070f7bfed), [Conversation History RAG](https://medium.com/@md.wasim3/lesson-15-conversation-history-rag-3daa75d545b6)
  *Why we use it:* Preserves source citations alongside `MessagesPlaceholder("chat_history")` across multi-turn chats.
- **`main.py` — Streamlit + LangChain + Chroma + Ollama chat UI & citations:** [Building a Local RAG-Based Chatbot Using ChromaDB, LangChain, Streamlit, and Ollama](https://medium.com/@Shamimw/building-a-local-rag-based-chatbot-using-chromadb-langchain-and-streamlit-and-ollama-9410559c8a4d), [Build Your Own RAG and Run It Locally: LangChain, Ollama & Streamlit](https://medium.com/@vndee.huynh/build-your-own-rag-and-run-it-locally-langchain-ollama-streamlit-181d42805895)
  *Why we use it:* Provides the native `st.chat_message` / `st.chat_input` UI, sidebar document upload, and expandable citation layout.
- **`evaluation.py` — RAG evaluation metrics (`Hit Rate`, `MRR`, latency):** [RAG Part 3: RAG Evaluation](https://medium.com/@Mustafa77/rag-part3-rag-evaluation-1d22c458d306), [Evaluating RAG Quality in LangChain Pipelines](https://medium.com/@kaushalsinh73/evaluating-rag-quality-in-langchain-pipelines-db8ee9552f76), [Evaluate Retrieval Quality in RAG Pipelines: MRR and Average Precision](https://medium.com/@nikhil.dharmaram/evaluate-retrieval-quality-in-rag-pipelines-mean-reciprocal-rank-mrr-and-average-precision-ap-5385486a3629)
  *Why we use it:* Quantifies retrieval recall (`Hit Rate`), rank order (`MRR`), and per-stage latency across test queries.

### GitHub
- **`ingestion.py` — `load_documents` (`DirectoryLoader` combining `.txt` and `.pdf`):** [langchain-ai/langchain#9749 — Loading multiple file types with `DirectoryLoader`](https://github.com/langchain-ai/langchain/issues/9749)
  *Why we use it:* Standard LangChain pattern for loading heterogeneous file extensions from one directory.
- **`retrieval.py`, `answer_generation.py` — Interactive `while True` RAG loop with ChromaDB:** [langchain-ai/langchain#11144 — Interactive RAG loop with ChromaDB](https://github.com/langchain-ai/langchain/issues/11144)
  *Why we use it:* Enables continuous terminal Q&A without re-initializing embeddings on every query.
- **`answer_generation.py` — Local Chroma + `HuggingFaceEmbeddings` + `ChatOllama`:** [hoangsonww/RAG-LangChain-AI-System](https://github.com/hoangsonww/RAG-LangChain-AI-System), [jlisojo/rag-chatbot](https://github.com/jlisojo/rag-chatbot)
  *Why we use it:* Demonstrates end-to-end local Chroma + HuggingFace + Ollama integration.
- **`history_aware_generation.py` — Conversational RAG with `chat_history`:** [justmeaprogrammer/end-to-end-chatBot-with-conversation-history](https://github.com/justmeaprogrammer/end-to-end-chatBot-with-conversation-history/blob/main/README.md)
  *Why we use it:* Reference layout for multi-turn conversational history in LangChain RAG.
- **`main.py`, `ingestion.py`, `retrieval.py`, `reranker.py` — Modular local Streamlit Hybrid RAG + Reranker + Ollama architecture:** [Zeesejo/RAG-app](https://github.com/Zeesejo/RAG-app), [ShashankS1011/advanced-hybrid-rag](https://github.com/ShashankS1011/advanced-hybrid-rag)
  *Why we use it:* Blueprint for separating ingestion, hybrid retrieval, reranking, and Streamlit UI into modular files.
- **`evaluation.py` — Retrieval evaluation (`Hit Rate` & `MRR`):** [Ramakm/RAG — End-to-End RAG Evaluation](https://github.com/Ramakm/RAG/blob/main/0.%20RAG%20Fundamentals/38_end-2-end_rag_evaluation/end-2-end_rag_evaluation.ipynb), [dalai2/RAG-Experiment](https://github.com/dalai2/RAG-Experiment/blob/main/README.md)
  *Why we use it:* Reference implementations for computing `Hit Rate@K` and `MRR` on RAG retrieval benchmarks.
#   M a c h i n e _ T e s t  
 