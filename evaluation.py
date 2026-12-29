# References:
# - Medium (RAG evaluation metrics & latency): https://medium.com/@Mustafa77/rag-part3-rag-evaluation-1d22c458d306
#   Why we use it: Measures retrieval and generation latencies alongside end-to-end RAG output quality.
# - Medium (Evaluating RAG quality in LangChain pipelines): https://medium.com/@kaushalsinh73/evaluating-rag-quality-in-langchain-pipelines-db8ee9552f76
#   Why we use it: Evaluates the actual LangChain pipeline quantitatively on a curated policy/company query dataset.
# - Medium (Retrieval quality: Hit Rate & MRR): https://medium.com/@nikhil.dharmaram/evaluate-retrieval-quality-in-rag-pipelines-mean-reciprocal-rank-mrr-and-average-precision-ap-5385486a3629
#   Why we use it: Computes Retrieval Recall, MRR, and Answer Accuracy to compare configurations and chunk sizes.

import argparse
import csv
import os
import re
import tempfile
import time
from typing import Any, Dict, List

from dotenv import load_dotenv
from langchain_chroma import Chroma

from answer_generation import REFUSAL_MESSAGE, generate_answer, get_llm
from ingestion import get_embedding_model, load_documents, split_documents
from log import log_rag_interaction, setup_logger
from reranker import get_reranker, rerank_documents
from retrieval import get_hybrid_retriever, get_vectorstore, retrieve_documents

load_dotenv()

logger = setup_logger("RAG-Evaluation")

UNANSWERABLE_MARKERS = {"unanswerable", "cannot be answered", "not answerable", "n/a", "none", "unknown", ""}


def load_questions_from_csv(csv_path: str) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load answerable and unanswerable questions from questions.csv."""
    answerable, unanswerable = [], []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            question = (row.get("question") or "").strip()
            expected_answer = (row.get("expected_answer") or "").strip()
            expected_source = (row.get("expected_source_file") or "").strip()
            expected_page_raw = (row.get("expected_page") or "").strip()

            is_unanswerable = (
                expected_source.lower() in UNANSWERABLE_MARKERS
                or expected_answer.lower() in UNANSWERABLE_MARKERS
                or "unanswerable" in expected_answer.lower()
                or "not contain" in expected_answer.lower()
            )
            if is_unanswerable:
                unanswerable.append({"question": question, "expected_answer": expected_answer})
            else:
                expected_page = int(expected_page_raw) if expected_page_raw.isdigit() else None
                answerable.append({
                    "question": question,
                    "expected_answer": expected_answer,
                    "expected_source_file": expected_source,
                    "expected_page": expected_page,
                })
    return answerable, unanswerable


def check_answer_correct(generated: str, expected: str) -> bool:
    """Check if generated answer contains the expected answer keywords/facts."""
    gen_norm = re.sub(r"[^a-z0-9.]+", " ", generated.lower()).strip()
    exp_norm = re.sub(r"[^a-z0-9.]+", " ", expected.lower()).strip()
    if not exp_norm:
        return False
    if exp_norm in gen_norm:
        return True
    stopwords = {"the", "and", "for", "with", "that", "this", "from", "was", "were", "are", "into", "their"}
    exp_tokens = [t for t in exp_norm.split() if len(t) > 2 and t not in stopwords]
    if not exp_tokens:
        return exp_norm in gen_norm
    matches = sum(1 for t in exp_tokens if t in gen_norm)
    return (matches / len(exp_tokens)) >= 0.6


def run_rag_pipeline(
    query: str,
    vectorstore,
    hybrid_retriever,
    compressor=None,
    llm=None,
    retrieval_only: bool = False,
) -> Dict[str, Any]:
    """Run thresholded hybrid retrieval (and optional reranking/generation) with latency tracking."""
    k_candidates = 6 if compressor is not None else 5

    retrieval_start = time.time()
    docs = retrieve_documents(query, hybrid_retriever, k=k_candidates, vectorstore=vectorstore)
    if compressor is not None and docs:
        docs = rerank_documents(query, docs, compressor)
    retrieval_latency = time.time() - retrieval_start

    generation_latency = 0.0
    response = ""
    if not retrieval_only and llm is not None:
        generation_start = time.time()
        response = generate_answer(query, docs, llm)
        generation_latency = time.time() - generation_start
    elif not docs:
        response = REFUSAL_MESSAGE

    sources = [doc.metadata.get("source", "unknown") for doc in docs]
    pages = [
        (doc.metadata.get("page") + 1) if doc.metadata.get("page") is not None else None
        for doc in docs
    ]
    log_rag_interaction(logger, query, sources, retrieval_latency, generation_latency)

    return {
        "query": query,
        "response": response,
        "retrieved_docs": docs,
        "retrieved_sources": sources,
        "retrieved_pages": pages,
        "retrieval_latency": retrieval_latency,
        "generation_latency": generation_latency,
    }


def evaluate_suite(
    answerable_dataset: List[Dict[str, Any]],
    unanswerable_dataset: List[Dict[str, Any]],
    vectorstore=None,
    use_reranker: bool = True,
    retrieval_only: bool = False,
) -> Dict[str, Any]:
    """Compute Retrieval Recall, MRR, Answer Accuracy, Refusal Accuracy, and latencies."""
    # Reference (Medium - Hit Rate & MRR):
    # https://medium.com/@nikhil.dharmaram/evaluate-retrieval-quality-in-rag-pipelines-mean-reciprocal-rank-mrr-and-average-precision-ap-5385486a3629
    if vectorstore is None:
        vectorstore = get_vectorstore()
    hybrid_retriever = get_hybrid_retriever(vectorstore=vectorstore, k=6 if use_reranker else 5)
    compressor = get_reranker(top_n=4) if use_reranker else None
    llm = None if retrieval_only else get_llm()

    source_hits = 0
    page_hits = 0
    page_total = 0
    answer_correct = 0
    reciprocal_ranks = []
    retrieval_latencies = []
    generation_latencies = []

    print("\n--- Answerable Questions ---")
    for idx, item in enumerate(answerable_dataset, 1):
        result = run_rag_pipeline(
            item["question"],
            vectorstore=vectorstore,
            hybrid_retriever=hybrid_retriever,
            compressor=compressor,
            llm=llm,
            retrieval_only=retrieval_only,
        )
        retrieval_latencies.append(result["retrieval_latency"])
        generation_latencies.append(result["generation_latency"])

        expected_source = item["expected_source_file"].lower()
        expected_page = item.get("expected_page")

        rank = None
        for pos, source in enumerate(result["retrieved_sources"], 1):
            if expected_source in source.lower():
                rank = pos
                break

        source_found = rank is not None
        if source_found:
            source_hits += 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)

        page_found = False
        if expected_page is not None:
            page_total += 1
            for source, page in zip(result["retrieved_sources"], result["retrieved_pages"]):
                if expected_source in source.lower() and page == expected_page:
                    page_found = True
                    page_hits += 1
                    break

        is_correct = False
        if not retrieval_only:
            is_correct = check_answer_correct(result["response"], item["expected_answer"])
            if is_correct:
                answer_correct += 1

        status = "RETRIEVED" if source_found else "MISS"
        if not retrieval_only:
            status += f" | ANSWER={'OK' if is_correct else 'FAIL'}"
        print(
            f"[{idx:02d}] {status} | expected={item['expected_source_file']}"
            + (f" p.{expected_page}" if expected_page else "")
            + f" | Q: {item['question']}"
        )
        if not retrieval_only and not is_correct:
            print(f"     Expected: {item['expected_answer']}")
            print(f"     Got:      {result['response'][:180]}")

    print("\n--- Unanswerable Questions (Refusal Check) ---")
    refusal_correct = 0
    for idx, item in enumerate(unanswerable_dataset, 1):
        result = run_rag_pipeline(
            item["question"],
            vectorstore=vectorstore,
            hybrid_retriever=hybrid_retriever,
            compressor=compressor,
            llm=llm,
            retrieval_only=retrieval_only,
        )
        refused = (not result["retrieved_docs"]) or ("don't have enough information" in result["response"].lower())
        if refused:
            refusal_correct += 1
        print(f"[U{idx}] {'REFUSED' if refused else 'HALLUCINATED'} | Q: {item['question']}")

    total_ans = len(answerable_dataset)
    total_ref = len(unanswerable_dataset)
    return {
        "total_questions": total_ans + total_ref,
        "answerable_count": total_ans,
        "unanswerable_count": total_ref,
        "source_hits": source_hits,
        "retrieval_recall": source_hits / total_ans if total_ans else 0.0,
        "page_recall": page_hits / page_total if page_total else 0.0,
        "mrr": sum(reciprocal_ranks) / total_ans if total_ans else 0.0,
        "answer_correct": answer_correct,
        "answer_accuracy": answer_correct / total_ans if total_ans else 0.0,
        "refusal_correct": refusal_correct,
        "refusal_accuracy": refusal_correct / total_ref if total_ref else 0.0,
        "avg_retrieval_latency": sum(retrieval_latencies) / total_ans if total_ans else 0.0,
        "avg_generation_latency": sum(generation_latencies) / total_ans if total_ans else 0.0,
    }


def compare_chunk_sizes(answerable_dataset, unanswerable_dataset, chunk_sizes=(500, 1000)):
    """Compare retrieval recall across two chunk sizes on temporary vector stores."""
    docs_path = "documents" if os.path.exists("documents") else "docs"
    documents = load_documents(docs_path)
    embedding_model = get_embedding_model()

    print("\n=== Chunk Size Recall Comparison ===")
    summary = []
    for size in chunk_sizes:
        overlap = max(50, size // 10)
        chunks = split_documents(documents, chunk_size=size, chunk_overlap=overlap)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            vs = Chroma.from_documents(
                documents=chunks,
                embedding=embedding_model,
                persist_directory=tmp_dir,
                collection_metadata={"hnsw:space": "cosine"},
            )
            metrics = evaluate_suite(
                answerable_dataset,
                unanswerable_dataset,
                vectorstore=vs,
                use_reranker=True,
                retrieval_only=True,
            )
            summary.append((size, len(chunks), metrics))

    print("\n--- Chunk Size Comparison Summary ---")
    for size, n_chunks, m in summary:
        print(
            f"chunk_size={size:<4} | chunks={n_chunks:<5} | "
            f"Retrieval Recall={m['retrieval_recall']*100:.2f}% ({m['source_hits']}/{m['answerable_count']}) | "
            f"Page Recall={m['page_recall']*100:.2f}% | MRR={m['mrr']:.2f} | "
            f"Refusal={m['refusal_correct']}/{m['unanswerable_count']}"
        )
    return summary


# Fallback 20-question benchmark (17 answerable across docs/ + 3 unanswerable) when questions.csv is absent
DEFAULT_ANSWERABLE_DATASET = [
    {"question": "What is the Document ID of the Personal Protective Equipment policy?", "expected_answer": "POL-WH-010", "expected_source_file": "Personal_Protective_Equipment_Selection_and_Use_Policy.pdf", "expected_page": 1},
    {"question": "What is the Document ID of the Construction Site Safety Management Policy?", "expected_answer": "POL-CS-001", "expected_source_file": "Construction_Site_Safety_Management_Policy.pdf", "expected_page": 1},
    {"question": "What is the Document ID of the Electrical Safety, Isolation and Lockout/Tagout Policy?", "expected_answer": "POL-WH-009", "expected_source_file": "Electrical_Safety_Isolation_and_Lockout_Tagout_Policy.pdf", "expected_page": 1},
    {"question": "What is the Document ID of the Fire Prevention, Hot Work and Fire Protection Policy?", "expected_answer": "POL-WH-007", "expected_source_file": "Fire_Prevention_Hot_Work_and_Fire_Protection_Policy.pdf", "expected_page": 1},
    {"question": "What is the Document ID of the Forklift and Powered Industrial Truck Safety Policy?", "expected_answer": "POL-WH-003", "expected_source_file": "Forklift_and_Powered_Industrial_Truck_Safety_Policy.pdf", "expected_page": 1},
    {"question": "What is the Document ID of the Hazardous Substances and Chemical Storage Policy?", "expected_answer": "POL-WH-006", "expected_source_file": "Hazardous_Substances_and_Chemical_Storage_Policy.pdf", "expected_page": 1},
    {"question": "What should a worker do on discovering an emergency involving hazardous substances?", "expected_answer": "raise the alarm warn people nearby stop work follow site response plan", "expected_source_file": "Hazardous_Substances_and_Chemical_Storage_Policy.pdf", "expected_page": 7},
    {"question": "What is the Document ID of the Lifting Operations, Cranes and Rigging Policy?", "expected_answer": "POL-CS-003", "expected_source_file": "Lifting_Operations_Cranes_and_Rigging_Policy.pdf", "expected_page": 1},
    {"question": "Why must load weight be verified before a crane lift instead of guessing?", "expected_answer": "Guessing the load weight is not an acceptable planning method", "expected_source_file": "Lifting_Operations_Cranes_and_Rigging_Policy.pdf", "expected_page": 3},
    {"question": "What is the Document ID of the Loading Bay, Dock Leveller and Trailer Safety Policy?", "expected_answer": "POL-WH-008", "expected_source_file": "Loading_Bay_Dock_Leveller_and_Trailer_Safety_Policy.pdf", "expected_page": 1},
    {"question": "What is the Document ID of the Manual Handling and Ergonomics Policy?", "expected_answer": "POL-WH-005", "expected_source_file": "Manual_Handling_and_Ergonomics_Policy.pdf", "expected_page": 1},
    {"question": "Who are the first three authors listed on the Attention Is All You Need paper?", "expected_answer": "Ashish Vaswani Noam Shazeer Niki Parmar", "expected_source_file": "attention-is-all-you-need.pdf", "expected_page": 1},
    {"question": "How much did Microsoft pay to acquire GitHub?", "expected_answer": "$7.5 billion", "expected_source_file": "Microsoft.txt", "expected_page": None},
    {"question": "Who founded Google and when was it founded?", "expected_answer": "Larry Page Sergey Brin September 4 1998", "expected_source_file": "Google.txt", "expected_page": None},
    {"question": "What was NVIDIA's first graphics accelerator called?", "expected_answer": "NV1", "expected_source_file": "Nvidia.txt", "expected_page": None},
    {"question": "Who founded SpaceX and in what year?", "expected_answer": "Elon Musk 2002", "expected_source_file": "SpaceX.txt", "expected_page": None},
    {"question": "Who incorporated Tesla Motors in July 2003?", "expected_answer": "Martin Eberhard Marc Tarpenning", "expected_source_file": "Tesla.txt", "expected_page": None},
]

DEFAULT_UNANSWERABLE_DATASET = [
    {"question": "What is the recipe for baking a chocolate cake?", "expected_answer": "unanswerable"},
    {"question": "Who won the 2022 FIFA World Cup?", "expected_answer": "unanswerable"},
    {"question": "How do I change a flat tire on a bicycle?", "expected_answer": "unanswerable"},
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval recall, answer accuracy, and refusal accuracy.")
    parser.add_argument("--csv", default="questions.csv", help="Path to questions.csv (falls back to built-in 20-question set if missing).")
    parser.add_argument("--no-reranker", action="store_true", help="Disable Cross-Encoder reranking.")
    parser.add_argument("--retrieval-only", action="store_true", help="Measure retrieval recall and refusal gating without LLM calls.")
    parser.add_argument("--compare-chunks", action="store_true", help="Compare retrieval recall at chunk_size=500 vs chunk_size=1000.")
    args = parser.parse_args()

    if os.path.exists(args.csv):
        answerable_qs, unanswerable_qs = load_questions_from_csv(args.csv)
        print(f"Loaded {len(answerable_qs) + len(unanswerable_qs)} questions from {args.csv}")
    else:
        answerable_qs, unanswerable_qs = DEFAULT_ANSWERABLE_DATASET, DEFAULT_UNANSWERABLE_DATASET
        print(f"{args.csv} not found; using built-in 20-question benchmark ({len(answerable_qs)} answerable, {len(unanswerable_qs)} unanswerable).")

    if args.compare_chunks:
        compare_chunk_sizes(answerable_qs, unanswerable_qs, chunk_sizes=(500, 1000))
    else:
        use_reranker = not args.no_reranker
        logger.info(f"Starting 20-question Evaluation (reranker={use_reranker}, retrieval_only={args.retrieval_only})...")
        metrics = evaluate_suite(
            answerable_qs,
            unanswerable_qs,
            use_reranker=use_reranker,
            retrieval_only=args.retrieval_only,
        )

        print("\n=== Evaluation Summary ===")
        print(f"Total Questions:      {metrics['total_questions']}")
        print(f"Retrieval Recall:     {metrics['source_hits']}/{metrics['answerable_count']} ({metrics['retrieval_recall']*100:.2f}%)")
        print(f"Page Recall:          {metrics['page_recall']*100:.2f}%")
        print(f"MRR:                  {metrics['mrr']:.2f}")
        if not args.retrieval_only:
            print(f"Answer Accuracy:      {metrics['answer_correct']}/{metrics['answerable_count']} ({metrics['answer_accuracy']*100:.2f}%)")
        print(f"Refusal Accuracy:     {metrics['refusal_correct']}/{metrics['unanswerable_count']} ({metrics['refusal_accuracy']*100:.2f}%)")
        print(f"Avg Retrieval Time:   {metrics['avg_retrieval_latency']:.3f}s")
        if not args.retrieval_only:
            print(f"Avg Generation Time:  {metrics['avg_generation_latency']:.3f}s")
