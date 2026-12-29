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
from langchain_chroma import Chroma
from langchain_classic.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

from log import log_rag_interaction, setup_logger

load_dotenv()

PERSIST_DIRECTORY = "db/chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "BAAI/bge-reranker-base"
LLM_MODEL = "qwen2.5:1.5b"

logger = setup_logger("RAG-Evaluation")


def build_retriever(use_reranker: bool = False):
    """Build hybrid retriever (BM25 + Chroma) with optional Cross-Encoder reranker."""
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
    )
    vectorstore = Chroma(
        persist_directory=PERSIST_DIRECTORY,
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )
    data = vectorstore.get()
    documents = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(data["documents"], data["metadatas"])
    ]
    if not documents:
        raise ValueError("Vector store is empty. Run `python ingestion.py` first.")

    k_candidates = 10 if use_reranker else 5
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": k_candidates})
    bm25_retriever = BM25Retriever.from_documents(documents)
    bm25_retriever.k = k_candidates

    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.4, 0.6],
    )

    if not use_reranker:
        return ensemble_retriever

    cross_encoder = HuggingFaceCrossEncoder(
        model_name=RERANKER_MODEL,
        model_kwargs={"device": "cpu"},
    )
    compressor = CrossEncoderReranker(model=cross_encoder, top_n=5)
    return ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=ensemble_retriever,
    )


def format_docs_with_citations(docs: List[Document]) -> str:
    formatted = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        location = f"{source}, page {page + 1}" if page is not None else source
        formatted.append(f"Content: {doc.page_content} [Source: {location}]")
    return "\n\n".join(formatted)


def run_rag_pipeline(
    query: str,
    retriever,
    chain=None,
    retrieval_only: bool = False,
) -> Dict[str, Any]:
    """Run retrieval (and optional LLM generation) while measuring latencies."""
    retrieval_start = time.time()
    retrieved_docs = retriever.invoke(query)[:5]
    retrieval_latency = time.time() - retrieval_start

    generation_latency = 0.0
    response = ""
    if not retrieval_only and chain is not None:
        generation_start = time.time()
        response = chain.invoke({
            "context": format_docs_with_citations(retrieved_docs),
            "query": query,
        })
        generation_latency = time.time() - generation_start

    sources = [doc.metadata.get("source", "unknown") for doc in retrieved_docs]
    log_rag_interaction(logger, query, sources, retrieval_latency, generation_latency)

    return {
        "query": query,
        "response": response,
        "retrieved_docs": retrieved_docs,
        "retrieved_sources": sources,
        "retrieval_latency": retrieval_latency,
        "generation_latency": generation_latency,
    }


def evaluate_retrieval(
    eval_dataset: List[Dict[str, str]],
    use_reranker: bool = False,
    retrieval_only: bool = False,
) -> Dict[str, float]:
    """Compute Hit Rate, MRR, and average latency across an evaluation dataset."""
    # Reference (Medium - Hit Rate & MRR):
    # https://medium.com/@nikhil.dharmaram/evaluate-retrieval-quality-in-rag-pipelines-mean-reciprocal-rank-mrr-and-average-precision-ap-5385486a3629
    retriever = build_retriever(use_reranker=use_reranker)

    chain = None
    if not retrieval_only:
        llm = ChatOllama(model=LLM_MODEL, temperature=0.1)
        prompt = ChatPromptTemplate.from_template(
            "Answer the query based only on the following context. "
            "Include citations referencing the source filename.\n\n"
            "Context:\n{context}\n\nQuery: {query}\n\nAnswer (with citations):"
        )
        chain = prompt | llm | StrOutputParser()

    hits = 0
    reciprocal_ranks = []
    retrieval_latencies = []
    generation_latencies = []

    for item in eval_dataset:
        query = item["query"]
        expected_source = item["expected_source"]

        result = run_rag_pipeline(
            query,
            retriever=retriever,
            chain=chain,
            retrieval_only=retrieval_only,
        )
        retrieval_latencies.append(result["retrieval_latency"])
        generation_latencies.append(result["generation_latency"])

        rank = None
        for idx, source in enumerate(result["retrieved_sources"], 1):
            if expected_source.lower() in source.lower():
                rank = idx
                break

        if rank is not None:
            hits += 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)

    total = len(eval_dataset)
    return {
        "Hit Rate": hits / total if total else 0.0,
        "MRR": sum(reciprocal_ranks) / total if total else 0.0,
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Hybrid RAG retrieval and generation.")
    parser.add_argument("--reranker", action="store_true", help="Enable Cross-Encoder reranking.")
    parser.add_argument("--retrieval-only", action="store_true", help="Evaluate retrieval metrics without LLM generation.")
    args = parser.parse_args()

    logger.info(
        f"Starting RAG Evaluation Suite (reranker={args.reranker}, retrieval_only={args.retrieval_only})..."
    )
    metrics = evaluate_retrieval(
        EVAL_DATASET,
        use_reranker=args.reranker,
        retrieval_only=args.retrieval_only,
    )

    print("\n--- Evaluation Results ---")
    print(f"Hit Rate: {metrics['Hit Rate'] * 100:.2f}%")
    print(f"MRR (Mean Reciprocal Rank): {metrics['MRR']:.2f}")
    print(f"Avg Retrieval Latency: {metrics['Avg Retrieval Latency (s)']:.3f}s")
    if not args.retrieval_only:
        print(f"Avg Generation Latency: {metrics['Avg Generation Latency (s)']:.3f}s")
