# Policy QA Citation — Local Hybrid RAG Pipeline

A completely local, privacy-preserving Retrieval-Augmented Generation (RAG) system for querying company policies and technical documents with verifiable file-and-page citations. Built with LangChain, PyMuPDF + RapidOCR, HuggingFace Sentence Transforme, BM25 + ChromaDB (Hybrid Search via Reciprocal Rank Fusion), BAAI Cross-Encoder Reranking, Ollama (`qwen2.5:1.5b`), and Streamlit.

---

## Pipeline Architecture

     main.py (Streamlit Web UI)
        ingestion.py (load .txt/.pdf + RapidOCR fallback -> db/chroma_db)
        history_aware_generation.py (rewrite follow-up query via chat_history)
        retrieval.py (BM25 + Chroma Hybrid Search via EnsembleRetriever RRF)
        reranker.py (CrossEncoderReranker: cross-encoder/ms-marco-MiniLM-L-6-v2 -> top 4)
        answer_generation.py (ChatOllama grounded answer + source/page citations)
        log.py (logs query, citations & latencies to logs/rag_app.log)



## Project Structure

| File | Purpose | How to Run |

| `main.py` | Streamlit Web UI entry point querying the pre-ingested `db/chroma_db` with chat history, reranker toggle, and expandable citations (optional UI upload is commented out) | `streamlit run main.py` |
| `ingestion.py` | Loads `.txt` (`utf-8-sig` / `autodetect_encoding`) and `.pdf` files (`PyMuPDFLoader` + `RapidOCR` fallback for scanned pages), chunks with `RecursiveCharacterTextSplitter`, embeds with `all-MiniLM-L6-v2`, and persists to `db/chroma_db` | `python ingestion.py` |
| `retrieval.py` | Standalone Hybrid Search CLI combining `BM25Retriever` (rebuilt from `db.get()`) + Chroma vector search via `EnsembleRetriever` (`weights=[0.4, 0.6]`) | `python retrieval.py` |
| `answer_generation.py` | Single-turn Hybrid RAG CLI generating grounded answers via `ChatOllama` (`qwen2.5:1.5b`) with `source` & `page` citations | `python answer_generation.py` |
| `history_aware_generation.py` | Multi-turn conversational Hybrid RAG CLI using `create_history_aware_retriever` and `MessagesPlaceholder("chat_history")` | `python history_aware_generation.py` |
| `reranker.py` | Two-stage Hybrid Search + Cross-Encoder Reranking CLI (`cross-encoder/ms-marco-MiniLM-L-6-v2` via `CrossEncoderReranker`) | `python reranker.py` |
| `evaluation.py` | Evaluation suite computing **Hit Rate**, **MRR**, and average retrieval/generation latency over `EVAL_DATASET` | `python evaluation.py` (`--retrieval-only`, `--reranker`) |
| `log.py` | Dual console + rotating file logger (`logs/rag_app.log`, 5 MB max, 3 backups) | `python log.py` |

---

## Models Used

1. **Embedding Model (`sentence-transformers/all-MiniLM-L6-v2`):** Converts document chunks and search queries into dense vectors consistently across ingestion, retrieval, QA, reranking, and evaluation.
2. **Cross-Encoder Reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`):** Re-scores candidate chunks retrieved by Hybrid Search and filters out irrelevant matches below `0.0`.
3. **Chat LLM (`qwen2.5:1.5b` via Ollama):** Rewrites conversational follow-up queries and generates grounded answers strictly from the cited context.

---

## Setup & Quickstart (From a Clean Clone)

1. **Create and activate a virtual environment, then install dependencies:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Ensure Ollama is running with `qwen2.5:1.5b` pulled:**
   ```powershell
   ollama pull qwen2.5:1.5b
   ```
3. **Ingest all documents (`documents/` or `docs/`) into `db/chroma_db`:**
   ```powershell
   python ingestion.py
   ```
4. **Run the 20-question evaluation suite (retrieval recall, answer accuracy, and refusal accuracy):**
   ```powershell
   python evaluation.py
   ```
   *(Use `--retrieval-only` for a fast retrieval + refusal check without LLM calls, `--compare-chunks` to benchmark `chunk_size=500` vs `1000`, or `--csv questions.csv` to point at a custom CSV.)*
5. **Launch the CLI or Streamlit UI:**
   ```powershell
   python answer_generation.py   # or python history_aware_generation.py
   streamlit run main.py
   ```

---

## Chunk Size Experiment & Selection

We compared `RecursiveCharacterTextSplitter` at `chunk_size=500` (`chunk_overlap=50`) vs `chunk_size=1000` (`chunk_overlap=100`) using `python evaluation.py --compare-chunks`:

| `chunk_size` | Total Chunks | Retrieval Recall | Page Recall | MRR | Refusal Accuracy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `500` | `3,542` | `94.12%` (`16/17`) | `66.67%` | `0.91` | `100.00%` (`3/3`) |
| **`1000` (chosen)** | **`1,633`** | **`94.12%` (`16/17`)** | **`75.00%`** | **`0.94`** | **`100.00%` (`3/3`)** |

**Choice:** We chose **`chunk_size=1000` (`chunk_overlap=100`)** because both sizes achieved `94.12%` document-level Retrieval Recall and `100%` refusal accuracy, while `chunk_size=1000` kept policy headers/rules intact within single chunks—improving **Page Recall (`75.00%` vs `66.67%`)** and **MRR (`0.94` vs `0.91`)** while cutting the Chroma/BM25 index size by more than half (`1,633` vs `3,542` chunks).

---

## Scanned Document Handling

`ingestion.py` loads PDFs page-by-page via `PyMuPDFLoader`, then runs an automatic OCR fallback (`_apply_ocr_to_empty_pages`) using `pymupdf` (`page.get_pixmap(dpi=200)`) and `rapidocr-onnxruntime` on any page whose extracted text is empty—preserving the exact `source` file and `page` metadata without requiring external Tesseract/Poppler binaries. *(Note: all 10 PDFs currently inside `docs/` already contain embedded digital text; the OCR fallback was verified on a synthetic 1-page image-only scanned PDF.)*

---

## Results (`python evaluation.py` on 20-Question Benchmark)

*Note: `questions.csv` was not present in the folder, so `evaluation.py` ran its built-in 20-question benchmark (`17` answerable questions across `docs/` + `3` unanswerable out-of-scope questions) using Hybrid Search (`BM25Retriever` + `Chroma`) + `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking + `ChatOllama` (`qwen2.5:1.5b`):*

- **Retrieval Recall:** `94.12%` (`16 / 17` answerable questions retrieved the expected source file; `Page Recall: 75.00%`, `MRR: 0.94`)
- **Answer Accuracy:** `88.24%` (`15 / 17` answerable questions answered accurately)
- **Refusal Accuracy:** `100.00%` (`3 / 3` unanswerable questions refused cleanly with `0` hallucinated citations)
- **Latency:** `Avg Retrieval Time: 0.420s` | `Avg Generation Time: 63.489s` (CPU Ollama)

**Where it fails:** On `[03]` (`Electrical_Safety_Isolation_and_Lockout_Tagout_Policy.pdf`), the correct PDF was retrieved (`RETRIEVED`), but the top-4 reranked chunks came from pages 2, 5, 8, and 9 rather than page 1 (which contains `POL-WH-009`), causing `qwen2.5:1.5b` to misreport the repeated page header `"SITESENSE | DEMONSTRATION DOCUMENT"` as the Document ID; and on `[12]` (`attention-is-all-you-need.pdf`, page 1), the query asking for the first three authors fell below the strict relevance/reranker cutoff because the author block is interleaved with asterisks and email addresses, causing an overly conservative refusal (`MISS`).

---

## References (Mapped by File & Section)

### Stack Overflow
- **`ingestion.py` — `load_documents` (`TextLoader` encoding & `autodetect_encoding`):** 
[Unable to read text data file using TextLoader from langchain.document_loaders]
(https://stackoverflow.com/questions/76600384/unable-to-read-text-data-file-using-textloader-from-langchain-document-loaders-l)

- **`ingestion.py` — `load_documents` (`DirectoryLoader` + `TextLoader` kwargs):** 
[LangChain TextLoader not functioning properly](https://stackoverflow.com/questions/77755329/langchain-textloader-not-functioning-properly)

- **`ingestion.py` — `load_documents` (PDF page loading & metadata):** 
[How can I use langchain.document_loaders PyPDFLoader for PDF documents]
(https://stackoverflow.com/questions/76675978/how-can-i-use-langchain-document-loaders-pypdfloader-for-pdf-documents-uploade)

- **`ingestion.py` — `_apply_ocr_to_empty_pages` (OCR fallback for scanned PDF pages via `pymupdf`):** 
[OCR a multipage PDF in Python](https://stackoverflow.com/questions/62429161/ocr-a-multipage-pdf-in-python)


- **`ingestion.py` — `load_documents` (Extracting text from PDFs for LangChain):** 
[LangChain model to extract key information from PDF](https://stackoverflow.com/questions/77810548/langchain-model-to-extract-key-information-from-pdf)

- **`ingestion.py`, `retrieval.py`, `answer_generation.py`, `history_aware_generation.py`, `main.py` — Local embeddings (`HuggingFaceEmbeddings`):** [How to substitute `OpenAIEmbeddings` with `HuggingFaceEmbeddings` in LangChain](https://stackoverflow.com/questions/76647679/how-to-substitute-the-openaiembeddings-with-huggingface-on-langchain)
 
 
- **`retrieval.py`, `answer_generation.py`, `history_aware_generation.py`, `reranker.py`, `main.py` — Hybrid Search (`db.get()` + `BM25Retriever` + `EnsembleRetriever` RRF) & Relevance Threshold:** [BM25Retriever + ChromaDB hybrid search optimization using LangChain](https://stackoverflow.com/questions/79477745/bm25retriever-chromadb-hybrid-search-optimization-using-langchain), [Chroma similarity_search_with_score & relevance threshold](https://stackoverflow.com/questions/76678783/langchains-chroma-vectordb-similarity-search-with-score-and-vectordb-similari)
  *Why we use it:* Rebuilds `BM25Retriever` from persisted Chroma chunks (`db.get()`), fuses keyword + semantic search via RRF, and refuses out-of-scope queries below `0.35` cosine relevance.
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


- **`retrieval.py`, `answer_generation.py`, `history_aware_generation.py`, `reranker.py`, `main.py` — Source & page citations (`doc.metadata`):** 
[Getting the source of information with LangChain](https://stackoverflow.com/questions/76369038/getting-the-source-of-information-with-langchain)

- **`history_aware_generation.py`, `main.py` — History-aware RAG (`create_history_aware_retriever` & `create_retrieval_chain`):** 
[LangChain RAG with history and citations](https://stackoverflow.com/questions/78411267/langchain-rag-with-history-and-citations)

- **`answer_generation.py`, `history_aware_generation.py` — `ChatOllama` / `ChatOpenAI` usage:**
 [Stack Overflow `langchain` frequent Q&A](https://stackoverflow.com/questions/tagged/langchain?tab=Frequent)

- **`main.py` — Streamlit chat state & `@st.cache_resource`:**
 [LangChain with ConversationBufferMemory in Streamlit application](https://stackoverflow.com/questions/76658904/langchain-with-conversationbuffermemory-in-streamlit-application-does-not-work)

- **`log.py` — Console + rotating file logging (`RotatingFileHandler` + `StreamHandler`):**
 [RotatingFileHandler with console logging](https://stackoverflow.com/questions/53464104/rotatingfilehandler-with-console-logging), 
 [How to use Python's RotatingFileHandler](https://stackoverflow.com/questions/40088496/how-to-use-pythons-rotatingfilehandler)



### Medium
- **`ingestion.py` — `load_documents` (Handling PDFs with images, tables, and scanned/multimodal content):** [RAG with Images and Tables: Enhancing Retrieval-Augmented Generation for Multimodal Content](https://medium.com/@ashwindevelops/rag-with-images-and-tables-enhancing-retrieval-augmented-generation-for-multimodal-content-a18da39571d5)

- **`retrieval.py`, `reranker.py`, `main.py` — Similarity threshold tuning for out-of-scope refusal:** [Better RAG Retrieval: Similarity with Threshold](https://meisinlee.medium.com/better-rag-retrieval-similarity-with-threshold-a6dbb535ef9e)
  *Why we use it:* Calibrates cosine relevance and Cross-Encoder score cutoffs so out-of-scope questions refuse honestly without calling the LLM.
- **`reranker.py`, `main.py` — Hybrid `EnsembleRetriever` + `HuggingFaceCrossEncoder` + `CrossEncoderReranker` + `ContextualCompressionRetriever`:** [A Practical Guide with Working Code for Building Retrieval-Augmented Systems](https://medium.com/@jhparmar/a-practical-guide-with-working-code-for-building-retrieval-augmented-systems-plus-a-look-at-the-96f679141aec)


- **`reranker.py` — Two-stage retrieval & reranking precision:** [The Critical Role of Rerankers in RAG](https://medium.com/@akanshak/the-critical-role-of-rerankers-in-rag-98309f52abe5)

- **`reranker.py` — Cross-encoder reranker architecture:** [RAG Series Part 10: Detailed Tour on Rerankers](https://medium.com/@hari.haran849/rag-series-part-10-detailed-tour-on-rerankers-671fa6804ff8)

- **`answer_generation.py` — Local RAG with LangChain & Ollama:** [Implement RAG with LangChain and Local Ollama Models](https://pierre-schwartz.medium.com/implement-rag-with-langchain-and-local-ollama-models-3212b168cc3c)
  *Why we use it:* Grounds answers completely locally using Ollama (`qwen2.5:1.5b`) and ChromaDB.
- **`history_aware_generation.py` — History-aware RAG & attribution:** [Building a RAG Pipeline with Source Attribution and History-Aware Chat Using LangChain and ChromaDB](https://medium.com/@smomoh96/building-a-rag-pipeline-with-source-attribution-and-history-aware-chat-using-langchain-and-chromadb-7ad070f7bfed), [Conversation History RAG](https://medium.com/@md.wasim3/lesson-15-conversation-history-rag-3daa75d545b6)
 
- **`main.py` — Streamlit + LangChain + Chroma + Ollama chat UI & citations:** [Building a Local RAG-Based Chatbot Using ChromaDB, LangChain, Streamlit, and Ollama](https://medium.com/@Shamimw/building-a-local-rag-based-chatbot-using-chromadb-langchain-and-streamlit-and-ollama-9410559c8a4d), [Build Your Own RAG and Run It Locally: LangChain, Ollama & Streamlit](https://medium.com/@vndee.huynh/build-your-own-rag-and-run-it-locally-langchain-ollama-streamlit-181d42805895)
 
- **`evaluation.py` — RAG evaluation metrics (`Hit Rate`, `MRR`, latency):** [RAG Part 3: RAG Evaluation](https://medium.com/@Mustafa77/rag-part3-rag-evaluation-1d22c458d306), [Evaluating RAG Quality in LangChain Pipelines](https://medium.com/@kaushalsinh73/evaluating-rag-quality-in-langchain-pipelines-db8ee9552f76), [Evaluate Retrieval Quality in RAG Pipelines: MRR and Average Precision](https://medium.com/@nikhil.dharmaram/evaluate-retrieval-quality-in-rag-pipelines-mean-reciprocal-rank-mrr-and-average-precision-ap-5385486a3629)
 

### GitHub

- **`ingestion.py` — `load_documents` (`DirectoryLoader` combining `.txt` and `.pdf`):** 
[langchain-ai/langchain#9749 — Loading multiple file types with `DirectoryLoader`](https://github.com/langchain-ai/langchain/issues/9749)

- **`retrieval.py`, `answer_generation.py` — Interactive `while True` RAG loop with ChromaDB:** 
[langchain-ai/langchain#11144 — Interactive RAG loop with ChromaDB](https://github.com/langchain-ai/langchain/issues/11144)


- **`answer_generation.py` — Local Chroma + `HuggingFaceEmbeddings` + `ChatOllama`:** 
[hoangsonww/RAG-LangChain-AI-System](https://github.com/hoangsonww/RAG-LangChain-AI-System), 
[jlisojo/rag-chatbot](https://github.com/jlisojo/rag-chatbot)

- **`history_aware_generation.py` — Conversational RAG with `chat_history`:** 
[justmeaprogrammer/end-to-end-chatBot-with-conversation-history](https://github.com/justmeaprogrammer/end-to-end-chatBot-with-conversation-history/blob/main/README.md)

- **`main.py`, `ingestion.py`, `retrieval.py`, `reranker.py` — Modular local Streamlit Hybrid RAG + Reranker + Ollama architecture:**
[Zeesejo/RAG-app](https://github.com/Zeesejo/RAG-app),
[ShashankS1011/advanced-hybrid-rag](https://github.com/ShashankS1011/advanced-hybrid-rag)

- **`evaluation.py` — Retrieval evaluation (`Hit Rate` & `MRR`):** 
[Ramakm/RAG — End-to-End RAG Evaluation](https://github.com/Ramakm/RAG/blob/main/0.%20RAG%20Fundamentals/38_end-2-end_rag_evaluation/end-2-end_rag_evaluation.ipynb), 
[dalai2/RAG-Experiment](https://github.com/dalai2/RAG-Experiment/blob/main/README.md)

---

## AI Assistant Disclosure & Known Limitations

- **AI Assistant Disclosure:** An AI coding assistant (Antigravity) was used to help debug Windows virtual environment/encoding issues, adapt Stack Overflow and Medium patterns across the modular Python files (`ingestion.py`, `retrieval.py`, `reranker.py`, `answer_generation.py`, `history_aware_generation.py`, `main.py`, `log.py`, `evaluation.py`), calibrate the out-of-scope refusal threshold, and update `README.md`.
- **Known Limitations:**
  - Local inference runs on CPU with `qwen2.5:1.5b`, which keeps the system 100% free and offline but takes ~15–25s per answer and can occasionally blend facts across adjacent chunks in long text files; switching `LLM_MODEL` to a larger model (e.g., `qwen2.5:3b` or `llama3.2`) improves accuracy.
  - The 10 PDFs currently inside `docs/` contain embedded digital text; scanned-PDF OCR (`pymupdf` + `rapidocr-onnxruntime`) was verified on a synthetic image-only PDF rather than live scanned site PDFs.
  - `BM25Retriever` runs in memory by loading chunks via `db.get()`, which is fast for ~1.6k chunks but would require external sparse indexing for very large corpora.
