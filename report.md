# Evaluation & Technical Report — Policy QA Citation

## 1. System Overview & Environment

- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (local CPU, 384-dim cosine similarity)
- **Vector Store:** ChromaDB (`db/chroma_db`, `hnsw:space=cosine`)
- **Hybrid Retrieval:** `BM25Retriever` (`rank-bm25`, rebuilt from persisted Chroma documents) + Chroma dense retrieval via `EnsembleRetriever` (`weights=[0.4, 0.6]`, Reciprocal Rank Fusion)
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (`top_n=4`, score cutoff `>= 0.0`)
- **Refusal Gate:** Cosine relevance score threshold `0.35` (`similarity_search_with_relevance_scores`) + Cross-Encoder cutoff `0.0` (refuses deterministically before calling the LLM)
- **Generator LLM:** Ollama `qwen2.5:1.5b` (local CPU, `temperature=0.1`)
- **OCR Fallback:** `pymupdf` (`get_pixmap(dpi=200)`) + `rapidocr-onnxruntime` on empty/scanned PDF pages

---

## 2. Corpus & Benchmark Dataset (`questions.csv`)

- **Corpus (`docs/`):** `15` files (`10` PDFs + `5` `.txt` files), totaling `119` document pages/files and `1,633` chunks at `chunk_size=1000`, `chunk_overlap=100`.
- **Evaluation Set (`questions.csv`):** `20` questions total:
  - `17` answerable questions spanning all 9 safety policy PDFs, `attention-is-all-you-need.pdf`, and all 5 `.txt` documents.
  - `3` deliberately unanswerable out-of-scope questions (`chocolate cake recipe`, `2022 FIFA World Cup`, `bicycle flat tire`).

---

## 3. Chunk Size Experiment (`chunk_size=500` vs `chunk_size=1000`)

Command run: `python evaluation.py --compare-chunks`

| `chunk_size` | `chunk_overlap` | Total Chunks | Retrieval Recall | Page Recall | MRR | Refusal Accuracy |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `500` | `50` | `3,542` | `94.12%` (`16/17`) | `66.67%` | `0.91` | `100.00%` (`3/3`) |
| **`1000` (Selected)** | **`100`** | **`1,633`** | **`94.12%` (`16/17`)** | **`75.00%`** | **`0.94`** | **`100.00%` (`3/3`)** |

**Why `chunk_size=1000` (`chunk_overlap=100`) was chosen:**
Document-level Retrieval Recall (`94.12%`) and Refusal Accuracy (`100%`) were identical at both sizes, but `chunk_size=1000` improved **Page Recall (`75.00%` vs `66.67%`)** and **MRR (`0.94` vs `0.91`)** because full policy cover blocks and rule paragraphs stayed intact within a single chunk, while cutting the total index size by over half (`1,633` vs `3,542` chunks).

---

## 4. Full 20-Question Evaluation Results

Command run: `python evaluation.py`

| Metric | Result |
| :--- | :--- |
| Total Questions Evaluated | `20` (`17` answerable, `3` unanswerable) |
| **Retrieval Recall (Document-level)** | **`94.12%` (`16 / 17`)** |
| **Page Recall** | **`75.00%`** |
| **Mean Reciprocal Rank (MRR)** | **`0.94`** |
| **Answer Accuracy** | **`88.24%` (`15 / 17`)** |
| **Refusal Accuracy** | **`100.00%` (`3 / 3`)** |
| Avg Retrieval Latency | `0.420s` |
| Avg Generation Latency | `63.489s` (local CPU `qwen2.5:1.5b`) |

### Per-Question Breakdown

| # | Question | Expected Source | Retrieval | Answer / Refusal |
| :--- | :--- | :--- | :--- | :--- |
| 01 | Document ID of Personal Protective Equipment policy | `Personal_Protective_Equipment_Selection_and_Use_Policy.pdf` p.1 | RETRIEVED | OK |
| 02 | Document ID of Construction Site Safety Management Policy | `Construction_Site_Safety_Management_Policy.pdf` p.1 | RETRIEVED | OK |
| 03 | Document ID of Electrical Safety, Isolation & Lockout/Tagout Policy | `Electrical_Safety_Isolation_and_Lockout_Tagout_Policy.pdf` p.1 | RETRIEVED | FAIL |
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

---

## 5. Failure Analysis

The system failed on two of the 17 answerable questions (`[03]` and `[12]`). On question `[03]` (*Document ID of Electrical Safety, Isolation and Lockout/Tagout Policy*), Hybrid Search retrieved the correct PDF, but the top-4 reranked chunks came from pages 2, 5, 8, and 9 rather than page 1 (where `POL-WH-009` appears), so the `1.5B` generator read the recurring page header (`"SITESENSE | DEMONSTRATION DOCUMENT"`) as the Document ID. On question `[12]` (*first three authors of Attention Is All You Need*), the author block on page 1 is interleaved with footnote asterisks and `@google.com` email strings, causing its dense similarity and Cross-Encoder scores to fall below the strict cutoff and triggering an overly conservative refusal rather than guessing.

---

## 6. Scanned PDF OCR Verification

- All `10` PDFs currently in `docs/` contain embedded digital text (`15,562` to `39,483` extracted characters per PDF).
- `_apply_ocr_to_empty_pages()` in `ingestion.py` was verified on a synthetic 1-page image-only PDF (`scanned.pdf`), successfully extracting `937` characters via `pymupdf` + `rapidocr-onnxruntime` while preserving `source` and `page` metadata.

---

## 7. Essential References

- **Official Documentation:** [LangChain How-To Guides](https://python.langchain.com/docs/how_to/), [Chroma Integration](https://python.langchain.com/docs/integrations/vectorstores/chroma/), [ChatOllama](https://python.langchain.com/docs/integrations/chat/ollama/), [Streamlit Chat API](https://docs.streamlit.io/develop/api-reference/chat)
- **Ingestion & OCR (`ingestion.py`):** [Stack Overflow #76600384](https://stackoverflow.com/questions/76600384/unable-to-read-text-data-file-using-textloader-from-langchain-document-loaders-l), [Stack Overflow #76675978](https://stackoverflow.com/questions/76675978/how-can-i-use-langchain-document-loaders-pypdfloader-for-pdf-documents-uploade), [Stack Overflow #62429161](https://stackoverflow.com/questions/62429161/ocr-a-multipage-pdf-in-python), [langchain-ai/langchain#9749](https://github.com/langchain-ai/langchain/issues/9749)
- **Hybrid Search, Embeddings & Thresholding (`retrieval.py`):** [Stack Overflow #76647679](https://stackoverflow.com/questions/76647679/how-to-substitute-the-openaiembeddings-with-huggingface-on-langchain), [Stack Overflow #79477745](https://stackoverflow.com/questions/79477745/bm25retriever-chromadb-hybrid-search-optimization-using-langchain), [Stack Overflow #76678783](https://stackoverflow.com/questions/76678783/langchains-chroma-vectordb-similarity-search-with-score-and-vectordb-similari), [Medium — Similarity Threshold](https://meisinlee.medium.com/better-rag-retrieval-similarity-with-threshold-a6dbb535ef9e)
- **Reranking, Generation & Citations (`reranker.py`, `answer_generation.py`, `history_aware_generation.py`):** [Medium — Hybrid + Reranker Guide](https://medium.com/@jhparmar/a-practical-guide-with-working-code-for-building-retrieval-augmented-systems-plus-a-look-at-the-96f679141aec), [Medium — Local Ollama RAG](https://pierre-schwartz.medium.com/implement-rag-with-langchain-and-local-ollama-models-3212b168cc3c), [Stack Overflow #76369038](https://stackoverflow.com/questions/76369038/getting-the-source-of-information-with-langchain), [Stack Overflow #78411267](https://stackoverflow.com/questions/78411267/langchain-rag-with-history-and-citations)
- **UI, Logging & Evaluation (`main.py`, `log.py`, `evaluation.py`):** [Stack Overflow #76658904](https://stackoverflow.com/questions/76658904/langchain-with-conversationbuffermemory-in-streamlit-application-does-not-work), [Stack Overflow #53464104](https://stackoverflow.com/questions/53464104/rotatingfilehandler-with-console-logging), [Medium — Hit Rate & MRR](https://medium.com/@nikhil.dharmaram/evaluate-retrieval-quality-in-rag-pipelines-mean-reciprocal-rank-mrr-and-average-precision-ap-5385486a3629), [Ramakm/RAG](https://github.com/Ramakm/RAG/blob/main/0.%20RAG%20Fundamentals/38_end-2-end_rag_evaluation/end-2-end_rag_evaluation.ipynb)
