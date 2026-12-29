# Policy QA Citation — Local Hybrid RAG Pipeline

A completely local, privacy-preserving Retrieval-Augmented Generation (RAG) system for querying internal policy and technical documents with verifiable source-file and page citations, built-in out-of-scope refusal, and a 20-question evaluation suite. Powered by LangChain, PyMuPDF + RapidOCR, HuggingFace Sentence Transformers (`all-MiniLM-L6-v2`), BM25 + ChromaDB (Hybrid Search via Reciprocal Rank Fusion), Cross-Encoder Reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`), Ollama (`qwen2.5:1.5b`), and Streamlit.

---

## Pipeline Architecture

```mermaid
flowchart TD
    subgraph Ingestion ["1. Document Ingestion (ingestion.py)"]
        A["docs/ (.pdf & .txt files)"] --> B["Loaders (PyMuPDFLoader & TextLoader)"]
        B --> C{"Empty PDF page text?"}
        C -- Yes --> D["RapidOCR Fallback (pymupdf 200 DPI)"]
        C -- No --> E["Preserve source & page metadata"]
        D --> E
        E --> F["RecursiveCharacterTextSplitter (chunk_size=1000, overlap=100)"]
        F --> G["HuggingFaceEmbeddings (all-MiniLM-L6-v2)"]
        G --> H[("ChromaDB (db/chroma_db)")]
    end

    subgraph Query ["2. Query, Retrieval, Reranking & Citation (main.py / CLI)"]
        Q["User Question"] --> R["History-Aware Rewriter (history_aware_generation.py)"]
        R --> S["Hybrid Retrieval (BM25 0.4 + Chroma 0.6 in retrieval.py)"]
        H -.-> S
        S --> T{"Dense relevance >= 0.35?"}
        T -- No --> X["Deterministic Refusal (I don't have enough information...)"]
        T -- Yes --> U["Cross-Encoder Reranker (reranker.py: score >= 0.0, top 4)"]
        U --> V{"Any chunks >= 0.0?"}
        V -- No --> X
        V -- Yes --> W["ChatOllama qwen2.5:1.5b (answer_generation.py)"]
        W --> Y["Grounded Answer + Source File & Page Citations"]
        Y --> Z["Rotating Log (log.py -> logs/rag_app.log)"]
    end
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

`ingestion.py` loads PDFs page-by-page via `PyMuPDFLoader`, then runs an automatic OCR fallback (`_apply_ocr_to_empty_pages`) using `pymupdf` (`page.get_pixmap(dpi=200)`) and `rapidocr-onnxruntime` on any page whose extracted text is empty—preserving the exact `source` file and `page` metadata without external Tesseract or Poppler binaries. All `10` PDFs currently inside `docs/` contain embedded digital text (`15,562` to `39,483` extracted characters per PDF); `_apply_ocr_to_empty_pages()` was verified on a synthetic 1-page image-only PDF (`937` characters extracted).

---

## Results (`questions.csv`)

Command run: `python evaluation.py`

- **Retrieval Recall (Document-level):** `94.12%` (`16 / 17` answerable questions; `Page Recall: 83.33%`, `MRR: 0.94`)
- **Answer Accuracy:** `94.12%` (`16 / 17` answerable questions answered accurately)
- **Refusal Accuracy:** `100.00%` (`3 / 3` unanswerable questions refused with `0` hallucinated citations)
- **Latency:** `Avg Retrieval Time: 0.508s` | `Avg Generation Time: 58.230s` (CPU Ollama)

### Per-Question Breakdown

| # | Question | Expected Source | Retrieval | Answer / Refusal |
| :--- | :--- | :--- | :--- | :--- |
| 01 | Document ID of Personal Protective Equipment policy | `Personal_Protective_Equipment_Selection_and_Use_Policy.pdf` p.1 | RETRIEVED | OK |
| 02 | Document ID of Construction Site Safety Management Policy | `Construction_Site_Safety_Management_Policy.pdf` p.1 | RETRIEVED | OK |
| 03 | Document ID of Electrical Safety, Isolation & Lockout/Tagout Policy | `Electrical_Safety_Isolation_and_Lockout_Tagout_Policy.pdf` p.1 | RETRIEVED | OK |
| 04 | Document ID of Fire Prevention, Hot Work & Fire Protection Policy | `Fire_Prevention_Hot_Work_and_Fire_Protection_Policy.pdf` p.1 | RETRIEVED | OK |
| 05 | Document ID of Forklift & Powered Industrial Truck Safety Policy | `Forklift_and_Powered_Industrial_Truck_Safety_Policy.pdf` p.1 | RETRIEVED | OK |
| 06 | Document ID of Hazardous Substances & Chemical Storage Policy | `Hazardous_Substances_and_Chemical_Storage_Policy.pdf` p.1 | RETRIEVED | OK |
| 07 | Emergency procedure for hazardous substances | `Hazardous_Substances_and_Chemical_Storage_Policy.pdf` p.7 | RETRIEVED | OK |
| 08 | Document ID of Lifting Operations, Cranes & Rigging Policy | `Lifting_Operations_Cranes_and_Rigging_Policy.pdf` p.1 | RETRIEVED | OK |
| 09 | Why load weight must be verified before crane lift | `Lifting_Operations_Cranes_and_Rigging_Policy.pdf` p.3 | RETRIEVED | OK |
| 10 | Document ID of Loading Bay, Dock Leveller & Trailer Safety Policy | `Loading_Bay_Dock_Leveller_and_Trailer_Safety_Policy.pdf` p.1 | RETRIEVED | OK |
| 11 | Document ID of Manual Handling & Ergonomics Policy | `Manual_Handling_and_Ergonomics_Policy.pdf` p.1 | RETRIEVED | OK |
| 12 | First three authors of *Attention Is All You Need* | `attention-is-all-you-need.pdf` p.1 | MISS | FAIL |
| 13 | Microsoft acquisition price for GitHub | `Microsoft.txt` | RETRIEVED | OK |
| 14 | Google founders and founding date | `Google.txt` | RETRIEVED | OK |
| 15 | NVIDIA's first graphics accelerator | `Nvidia.txt` | RETRIEVED | OK |
| 16 | SpaceX founder and founding year | `SpaceX.txt` | RETRIEVED | OK |
| 17 | Founders who incorporated Tesla Motors in July 2003 | `Tesla.txt` | RETRIEVED | OK |
| U1 | Recipe for baking a chocolate cake | `unanswerable` | — | REFUSED |
| U2 | Winner of the 2022 FIFA World Cup | `unanswerable` | — | REFUSED |
| U3 | How to change a flat tire on a bicycle | `unanswerable` | — | REFUSED |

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
  - Local inference runs on CPU with `qwen2.5:1.5b`, which keeps the system 100% free and offline but takes ~15–25s per interactive answer (and ~58s per question in the eval loop); switching `LLM_MODEL` to a larger model improves accuracy.
  - All `10` PDFs currently inside `docs/` contain embedded digital text; scanned-PDF OCR (`pymupdf` + `rapidocr-onnxruntime`) was verified on a synthetic image-only PDF.
  - `BM25Retriever` runs in memory by loading chunks via `db.get()`, which is fast for ~1.6k chunks but would require an external sparse index for very large corpora.
