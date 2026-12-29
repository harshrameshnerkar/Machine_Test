# References:
# - Medium (RAG evaluation metrics & latency): https://medium.com/@Mustafa77/rag-part3-rag-evaluation-1d22c458d306
#   Why we use it: Measures retrieval and generation latencies alongside end-to-end RAG output quality.
# - Medium (Evaluating RAG quality in LangChain pipelines): https://medium.com/@kaushalsinh73/evaluating-rag-quality-in-langchain-pipelines-db8ee9552f76
#   Why we use it: Evaluates the actual LangChain pipeline quantitatively on a curated policy/company query dataset.
# - Medium (Retrieval quality: Hit Rate & MRR): https://medium.com/@nikhil.dharmaram/evaluate-retrieval-quality-in-rag-pipelines-mean-reciprocal-rank-mrr-and-average-precision-ap-5385486a3629
#   Why we use it: Computes Hit Rate@K (recall) and Mean Reciprocal Rank (ranking precision) to compare Hybrid vs. Reranker.

import argparse
import time
from typing import Any, Dict, List

from dotenv import load_dotenv
from langchain_core.documents import Document

from answer_generation import REFUSAL_MESSAGE, format_docs, generate_answer, get_llm
from log import log_rag_interaction, setup_logger
from reranker import get_reranker, rerank_documents
from retrieval import get_hybrid_retriever, get_vectorstore, retrieve_documents

load_dotenv()

logger = setup_logger("RAG-Evaluation")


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
    log_rag_interaction(logger, query, sources, retrieval_latency, generation_latency)

    return {
        "query": query,
        "response": response,
        "retrieved_docs": docs,
        "retrieved_sources": sources,
        "retrieval_latency": retrieval_latency,
        "generation_latency": generation_latency,
    }


def evaluate_suite(
    eval_dataset: List[Dict[str, str]],
    refusal_dataset: List[str],
    use_reranker: bool = False,
    retrieval_only: bool = False,
) -> Dict[str, float]:
    """Compute Hit Rate, MRR, Refusal Accuracy, and average latencies."""
    # Reference (Medium - Hit Rate & MRR):
    # https://medium.com/@nikhil.dharmaram/evaluate-retrieval-quality-in-rag-pipelines-mean-reciprocal-rank-mrr-and-average-precision-ap-5385486a3629
    vectorstore = get_vectorstore()
    hybrid_retriever = get_hybrid_retriever(vectorstore=vectorstore, k=6 if use_reranker else 5)
    compressor = get_reranker(top_n=4) if use_reranker else None
    llm = None if retrieval_only else get_llm()

    hits = 0
    reciprocal_ranks = []
    retrieval_latencies = []
    generation_latencies = []

    for item in eval_dataset:
        result = run_rag_pipeline(
            item["query"],
            vectorstore=vectorstore,
            hybrid_retriever=hybrid_retriever,
            compressor=compressor,
            llm=llm,
            retrieval_only=retrieval_only,
        )
        retrieval_latencies.append(result["retrieval_latency"])
        generation_latencies.append(result["generation_latency"])

        expected_source = item["expected_source"].lower()
        rank = None
        for idx, source in enumerate(result["retrieved_sources"], 1):
            if expected_source in source.lower():
                rank = idx
                break

        if rank is not None:
            hits += 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)

    refusal_correct = 0
    for query in refusal_dataset:
        result = run_rag_pipeline(
            query,
            vectorstore=vectorstore,
            hybrid_retriever=hybrid_retriever,
            compressor=compressor,
            llm=llm,
            retrieval_only=retrieval_only,
        )
        if not result["retrieved_docs"]:
            refusal_correct += 1

    total = len(eval_dataset)
    total_refusal = len(refusal_dataset)
    return {
        "Hit Rate": hits / total if total else 0.0,
        "MRR": sum(reciprocal_ranks) / total if total else 0.0,
        "Refusal Accuracy": refusal_correct / total_refusal if total_refusal else 0.0,
        "Avg Retrieval Latency (s)": sum(retrieval_latencies) / total if total else 0.0,
        "Avg Generation Latency (s)": sum(generation_latencies) / total if total else 0.0,
    }


EVAL_DATASET = [
    {
        "query": "What is the Document ID of the Personal Protective Equipment policy?",
        "expected_source": "Personal_Protective_Equipment_Selection_and_Use_Policy.pdf",
    },
    {
        "query": "What should a worker do on discovering an emergency involving hazardous substances?",
        "expected_source": "Hazardous_Substances_and_Chemical_Storage_Policy.pdf",
    },
    {
        "query": "Why must load weight be verified before a crane lift instead of guessing?",
        "expected_source": "Lifting_Operations_Cranes_and_Rigging_Policy.pdf",
    },
    {
        "query": "How much did Microsoft pay to acquire GitHub?",
        "expected_source": "Microsoft.txt",
    },
    {
        "query": "Who founded Google and when was it founded?",
        "expected_source": "Google.txt",
    },
]

REFUSAL_DATASET = [
    "What is the recipe for baking a chocolate cake?",
    "Who won the 2022 FIFA World Cup?",
    "How do I change a flat tire on a bicycle?",
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Hybrid RAG retrieval, refusal, and generation.")
    parser.add_argument("--reranker", action="store_true", help="Enable Cross-Encoder reranking.")
    parser.add_argument("--retrieval-only", action="store_true", help="Evaluate retrieval & refusal gating without LLM calls.")
    args = parser.parse_args()

    logger.info(
        f"Starting RAG Evaluation Suite (reranker={args.reranker}, retrieval_only={args.retrieval_only})..."
    )
    metrics = evaluate_suite(
        EVAL_DATASET,
        REFUSAL_DATASET,
        use_reranker=args.reranker,
        retrieval_only=args.retrieval_only,
    )

    print("\n--- Evaluation Results ---")
    print(f"Hit Rate: {metrics['Hit Rate'] * 100:.2f}%")
    print(f"MRR (Mean Reciprocal Rank): {metrics['MRR']:.2f}")
    print(f"Refusal Accuracy: {metrics['Refusal Accuracy'] * 100:.2f}%")
    print(f"Avg Retrieval Latency: {metrics['Avg Retrieval Latency (s)']:.3f}s")
    if not args.retrieval_only:
        print(f"Avg Generation Latency: {metrics['Avg Generation Latency (s)']:.3f}s")
