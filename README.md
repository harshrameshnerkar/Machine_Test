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
   python answer_generation.py                    # interactive CLI
   python answer_generation.py --query "..."      # single-question CLI
   python history_aware_generation.py             # multi-turn chat CLI
   streamlit run main.py                          # web UI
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

- **Retrieval Recall (Document-level):** `94.12%` (`16 / 17` answerable questions; `Page Recall: 83.33%`, `MRR: 0.94`)
- **Answer Accuracy:** `94.12%` (`16 / 17` answerable questions answered accurately)
- **Refusal Accuracy:** `100.00%` (`3 / 3` unanswerable questions refused with `0` hallucinated citations)
- **Latency:** `Avg Retrieval Time: 0.508s` | `Avg Generation Time: 58.230s` (CPU Ollama)

**Where it fails:** On `[12]` (`attention-is-all-you-need.pdf`, page 1: *"Who are the first three authors listed on the Attention Is All You Need paper?"*), page 1 lists the author names alongside affiliation lines and `@google.com` email strings without terms like `"authors"` or `"paper"`, so both dense cosine search and BM25 rank `Google.txt` higher, failing the `0.35` relevance / `0.0` reranker cutoff and triggering an overly conservative refusal (`MISS`) rather than guessing.

---

## Essential References

- **LangChain How-To Guides (Document Loaders, Splitters, Retrievers):** https://python.langchain.com/docs/how_to/
- **LangChain Chroma Integration (`similarity_search_with_relevance_scores`):** https://python.langchain.com/docs/integrations/vectorstores/chroma/
- **LangChain Ollama Integration (`ChatOllama`):** https://python.langchain.com/docs/integrations/chat/ollama/
- **Streamlit Chat & Caching API (`st.chat_message`, `st.cache_resource`):** https://docs.streamlit.io/develop/api-reference/chat

---

## AI Assistant Disclosure & Known Limitations

- **AI Assistant Disclosure:** An AI coding assistant (Antigravity) was used to help implement, debug, and test the RAG pipeline modules, evaluation suite, and documentation.

- **Known Limitations:**
  - Local inference runs on CPU with `qwen2.5:1.5b`, which keeps the system 100% free and offline but takes ~15–25s per interactive answer (and ~63s per question in the cold eval loop); switching `LLM_MODEL` to a larger model improves accuracy.
  - All `10` PDFs currently inside `docs/` contain embedded digital text; scanned-PDF OCR (`pymupdf` + `rapidocr-onnxruntime`) was verified on a synthetic image-only PDF.
  - `BM25Retriever` runs in memory by loading chunks via `db.get()`, which is fast for ~1.6k chunks but would require an external sparse index for very large corpora.
