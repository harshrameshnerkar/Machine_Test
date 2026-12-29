# Policy QA Citation — Local Hybrid RAG Pipeline

A completely local, privacy-preserving Retrieval-Augmented Generation (RAG) system for querying internal policy and technical documents with verifiable source-file and page citations, built-in out-of-scope refusal, and a 20-question evaluation suite. Powered by LangChain, PyMuPDF + RapidOCR, HuggingFace Sentence Transformers (`all-MiniLM-L6-v2`), BM25 + ChromaDB (Hybrid Search via Reciprocal Rank Fusion), Cross-Encoder Reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`), Ollama (`qwen2.5:1.5b`), and Streamlit.

---

## Pipeline Architecture

```text
main.py (Streamlit Web UI) / CLI
 └── ingestion.py (load .txt/.pdf + RapidOCR fallback -> db/chroma_db)
 └── history_aware_generation.py (rewrite follow-up query via chat_history)
 └── retrieval.py (BM25 + Chroma Hybrid Search via EnsembleRetriever RRF)
 └── reranker.py (CrossEncoderReranker: cross-encoder/ms-marco-MiniLM-L-6-v2 -> top 4)
 └── answer_generation.py (ChatOllama grounded answer + source/page citations)
 └── log.py (logs queries, citations & latencies to logs/rag_app.log)
```

---

## Project Structure

| File | Purpose | How to Run |
| :--- | :--- | :--- |
| `main.py` | Streamlit Web UI entry point querying the pre-ingested `db/chroma_db` with chat history, reranker toggle, and expandable citations | `streamlit run main.py` |
| `ingestion.py` | Loads `.txt` and `.pdf` files (`PyMuPDFLoader` + `RapidOCR` fallback for scanned pages), chunks with `RecursiveCharacterTextSplitter`, embeds with `all-MiniLM-L6-v2`, and persists to `db/chroma_db` | `python ingestion.py` |
| `retrieval.py` | Standalone Hybrid Search CLI combining `BM25Retriever` (rebuilt from `db.get()`) + Chroma vector search via `EnsembleRetriever` (`weights=[0.4, 0.6]`) and relevance threshold `0.35` | `python retrieval.py` |
| `reranker.py` | Two-stage Hybrid Search + Cross-Encoder Reranking CLI (`cross-encoder/ms-marco-MiniLM-L-6-v2` via `CrossEncoderReranker`, score cutoff `>= 0.0`) | `python reranker.py` |
| `answer_generation.py` | Single-turn Hybrid RAG CLI generating grounded answers via `ChatOllama` (`qwen2.5:1.5b`) with `source` & `page` citations and deterministic refusal | `python answer_generation.py` |
| `history_aware_generation.py` | Multi-turn conversational Hybrid RAG CLI using `create_history_aware_retriever` and `MessagesPlaceholder("chat_history")` | `python history_aware_generation.py` |
| `evaluation.py` | End-to-end evaluation suite computing Retrieval Recall, Page Recall, MRR, Answer Accuracy, Refusal Accuracy, and latencies over `questions.csv` | `python evaluation.py` |
| `log.py` | Dual console + rotating file logger (`logs/rag_app.log`, 5 MB max, 3 backups) | `python log.py` |
| `questions.csv` | 20-question evaluation benchmark (`17` answerable + `3` unanswerable) | — |
| `report.md` | Full evaluation report, per-question breakdown, chunk-size benchmark, failure analysis, and OCR verification | — |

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
2. **Configure `.env` (copy `.env.example` or create `.env`):**
   ```env
   OLLAMA_HOST=http://127.0.0.1:11434
   ```
3. **Ensure Ollama is running with `qwen2.5:1.5b` pulled:**
   ```powershell
   ollama pull qwen2.5:1.5b
   ```
4. **Ingest all documents (`documents/` or `docs/`) into `db/chroma_db`:**
   ```powershell
   python ingestion.py
   ```
5. **Run the 20-question evaluation suite (`questions.csv`):**
   ```powershell
   python evaluation.py
   ```
   *(Optional flags: `--retrieval-only` for fast retrieval + refusal verification without LLM calls, `--compare-chunks` to benchmark `chunk_size=500` vs `1000`, or `--csv <path>` to evaluate a custom CSV.)*
6. **Launch the CLI or Streamlit UI:**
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

**Choice:** **`chunk_size=1000` (`chunk_overlap=100`)** achieved the same `94.12%` document-level Retrieval Recall and `100%` refusal accuracy while keeping policy headers and rules intact within single chunks—improving **Page Recall (`75.00%` vs `66.67%`)** and **MRR (`0.94` vs `0.91`)** and cutting the index size by over half (`1,633` vs `3,542` chunks).

---

## Scanned Document Handling

`ingestion.py` loads PDFs page-by-page via `PyMuPDFLoader`, then runs an automatic OCR fallback (`_apply_ocr_to_empty_pages`) using `pymupdf` (`page.get_pixmap(dpi=200)`) and `rapidocr-onnxruntime` on any page whose extracted text is empty—preserving the exact `source` file and `page` metadata without external Tesseract or Poppler binaries.

---

## Results Summary (`questions.csv`)

Full per-question results and methodology are documented in [`report.md`](./report.md).

- **Retrieval Recall (Document-level):** `94.12%` (`16 / 17` answerable questions; `Page Recall: 75.00%`, `MRR: 0.94`)
- **Answer Accuracy:** `88.24%` (`15 / 17` answerable questions answered accurately)
- **Refusal Accuracy:** `100.00%` (`3 / 3` unanswerable questions refused with `0` hallucinated citations)
- **Latency:** `Avg Retrieval Time: 0.420s` | `Avg Generation Time: 63.489s` (CPU Ollama)

**Where it fails:** On `[03]` (`Electrical_Safety_Isolation_and_Lockout_Tagout_Policy.pdf`), the correct PDF was retrieved, but the top-4 reranked chunks came from pages 2, 5, 8, and 9 rather than page 1 (which contains `POL-WH-009`), causing `qwen2.5:1.5b` to report the recurring page header `"SITESENSE | DEMONSTRATION DOCUMENT"` as the Document ID. On `[12]` (`attention-is-all-you-need.pdf`, page 1), the query asking for the first three authors fell below the strict relevance/reranker cutoff because the author block is interleaved with footnote asterisks and email strings, causing an overly conservative refusal (`MISS`).

---

## Essential References

### Official Documentation
- **LangChain Document Loaders, Text Splitters & Retrievers:** https://python.langchain.com/docs/how_to/
- **ChromaDB + LangChain Integration (`similarity_search_with_relevance_scores`):** https://python.langchain.com/docs/integrations/vectorstores/chroma/
- **Ollama + LangChain (`ChatOllama`):** https://python.langchain.com/docs/integrations/chat/ollama/
- **Streamlit Chat Elements & Caching (`st.chat_message`, `st.cache_resource`):** https://docs.streamlit.io/develop/api-reference/chat

### Community References (Stack Overflow, Medium & GitHub)
- **UTF-8 / Mixed Encoding `TextLoader` & `DirectoryLoader` (`ingestion.py`):** [Stack Overflow #76600384](https://stackoverflow.com/questions/76600384/unable-to-read-text-data-file-using-textloader-from-langchain-document-loaders-l), [langchain-ai/langchain#9749](https://github.com/langchain-ai/langchain/issues/9749)
- **PDF Page Extraction & Scanned-Page OCR Fallback (`ingestion.py`):** [Stack Overflow #76675978](https://stackoverflow.com/questions/76675978/how-can-i-use-langchain-document-loaders-pypdfloader-for-pdf-documents-uploade), [Stack Overflow #62429161](https://stackoverflow.com/questions/62429161/ocr-a-multipage-pdf-in-python)
- **Local `HuggingFaceEmbeddings` & `ChatOllama` LCEL (`ingestion.py`, `retrieval.py`, `answer_generation.py`):** [Stack Overflow #76647679](https://stackoverflow.com/questions/76647679/how-to-substitute-the-openaiembeddings-with-huggingface-on-langchain), [Medium — Local Ollama RAG](https://pierre-schwartz.medium.com/implement-rag-with-langchain-and-local-ollama-models-3212b168cc3c)
- **Hybrid Search (`BM25Retriever` + Chroma `EnsembleRetriever`) & Score Thresholding (`retrieval.py`):** [Stack Overflow #79477745](https://stackoverflow.com/questions/79477745/bm25retriever-chromadb-hybrid-search-optimization-using-langchain), [Stack Overflow #76678783](https://stackoverflow.com/questions/76678783/langchains-chroma-vectordb-similarity-search-with-score-and-vectordb-similari), [Medium — Similarity Threshold](https://meisinlee.medium.com/better-rag-retrieval-similarity-with-threshold-a6dbb535ef9e)
- **Cross-Encoder Reranking (`reranker.py`) & Metadata Citations (`answer_generation.py`):** [Medium — Practical Hybrid + Reranker Guide](https://medium.com/@jhparmar/a-practical-guide-with-working-code-for-building-retrieval-augmented-systems-plus-a-look-at-the-96f679141aec), [Stack Overflow #76369038](https://stackoverflow.com/questions/76369038/getting-the-source-of-information-with-langchain)
- **History-Aware Query Reformulation (`history_aware_generation.py`):** [Stack Overflow #78411267](https://stackoverflow.com/questions/78411267/langchain-rag-with-history-and-citations)
- **Streamlit UI Caching & Rotating Logging (`main.py`, `log.py`):** [Stack Overflow #76658904](https://stackoverflow.com/questions/76658904/langchain-with-conversationbuffermemory-in-streamlit-application-does-not-work), [Stack Overflow #53464104](https://stackoverflow.com/questions/53464104/rotatingfilehandler-with-console-logging)
- **RAG Retrieval Recall & MRR Evaluation (`evaluation.py`):** [Medium — Hit Rate & MRR](https://medium.com/@nikhil.dharmaram/evaluate-retrieval-quality-in-rag-pipelines-mean-reciprocal-rank-mrr-and-average-precision-ap-5385486a3629), [Ramakm/RAG](https://github.com/Ramakm/RAG/blob/main/0.%20RAG%20Fundamentals/38_end-2-end_rag_evaluation/end-2-end_rag_evaluation.ipynb)

---

## AI Assistant Disclosure & Known Limitations

- **AI Assistant Disclosure:** An AI coding assistant (Antigravity) was used to help debug Windows virtual environment/encoding issues, structure and clean up the Python modules using standard LangChain/Streamlit/ChromaDB community patterns, calibrate the out-of-scope refusal threshold, run evaluations, and author documentation (`README.md`, `report.md`).
- **Known Limitations:**
  - Local inference runs on CPU with `qwen2.5:1.5b`, which keeps the system 100% free and offline but takes ~15–25s per interactive answer (and ~63s per question in the cold eval loop); switching `LLM_MODEL` to a larger model improves accuracy.
  - All `10` PDFs currently inside `docs/` contain embedded digital text; scanned-PDF OCR (`pymupdf` + `rapidocr-onnxruntime`) was verified on a synthetic image-only PDF.
  - `BM25Retriever` runs in memory by loading chunks via `db.get()`, which is fast for ~1.6k chunks but would require an external sparse index for very large corpora.
