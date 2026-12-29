# References:
# - Medium (Hybrid EnsembleRetriever + HuggingFaceCrossEncoder + CrossEncoderReranker + ContextualCompressionRetriever):
#   https://medium.com/@jhparmar/a-practical-guide-with-working-code-for-building-retrieval-augmented-systems-plus-a-look-at-the-96f679141aec
#   Why we use it: Combines fast hybrid recall (k=6) with joint query-document Cross-Encoder scoring (top_n=4) for precision.
# - Medium (Two-stage reranking): https://medium.com/@akanshak/the-critical-role-of-rerankers-in-rag-98309f52abe5
#   Why we use it: Filters out noisy BM25/vector candidates before passing context to the LLM.
# - Stack Overflow (Source citations): https://stackoverflow.com/questions/76369038/getting-the-source-of-information-with-langchain
#   Why we use it: Reports the exact file path and page number of each reranked chunk.

from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from dotenv import load_dotenv

from retrieval import get_hybrid_retriever, get_vectorstore, retrieve_documents

load_dotenv()

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL = "qwen2.5:1.5b"
REFUSAL_MESSAGE = "I don't have enough information to answer that question based on the provided documents."


def get_reranker(model_name: str = RERANKER_MODEL, top_n: int = 4):
    """Initialize fast local Cross-Encoder reranker compressor."""
    # Reference (Medium): https://medium.com/@jhparmar/a-practical-guide-with-working-code-for-building-retrieval-augmented-systems-plus-a-look-at-the-96f679141aec
    cross_encoder = HuggingFaceCrossEncoder(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
    )
    return CrossEncoderReranker(model=cross_encoder, top_n=top_n)


def rerank_documents(query: str, documents, compressor, min_score: float = 0.0):
    """Rerank candidate documents and drop irrelevant chunks below min_score."""
    if not documents:
        return []
    scores = compressor.model.score([(query, doc.page_content) for doc in documents])
    scored_docs = sorted(
        [(doc, float(score)) for doc, score in zip(documents, scores) if float(score) >= min_score],
        key=lambda x: x[1],
        reverse=True,
    )
    return [doc for doc, _ in scored_docs[: compressor.top_n]]


def main():
    vectorstore = get_vectorstore()
    ensemble_retriever = get_hybrid_retriever(vectorstore=vectorstore, k=6)
    compressor = get_reranker(top_n=4)

    llm = ChatOllama(model=LLM_MODEL, temperature=0.1)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a helpful assistant. Provide a clear, detailed, and relevant paragraph (4-6 sentences) "
            "strictly based on the following reranked context, including supporting facts, dates, and details "
            "when available—avoid one-sentence replies when the context contains more information. Cite the source "
            "file (and page if available). If the answer is not in the context, "
            f'say "{REFUSAL_MESSAGE}"',
        ),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ])

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = prompt | llm | StrOutputParser()

    print("=== Hybrid Search + Cross-Encoder Reranker CLI (Ollama + Chroma) ===")
    print("Type your question below. Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            query = input("\nAsk a question > ").strip()

            if query.lower() in ["exit", "quit", "q"]:
                print("Exiting reranker CLI. Goodbye!")
                break

            if not query:
                continue

            print("Retrieving and reranking documents...")
            candidates = retrieve_documents(query, ensemble_retriever, k=6, vectorstore=vectorstore)
            relevant_docs = rerank_documents(query, candidates, compressor)

            if not relevant_docs:
                print(f"\n--- Reranked Answer ---\n{REFUSAL_MESSAGE}")
                print("\n--- Reranked Sources & Citations ---\nNo matching source documents found.")
                continue

            answer = chain.invoke({"context": format_docs(relevant_docs), "question": query})

            print("\n--- Reranked Answer ---")
            print(answer.strip())

            print("\n--- Reranked Sources & Citations ---")
            for i, doc in enumerate(relevant_docs, 1):
                source = doc.metadata.get("source", "Unknown Source")
                page = doc.metadata.get("page")
                location = f"{source}, page {page + 1}" if page is not None else source
                print(f"[{i}] File: {location}")

        except KeyboardInterrupt:
            print("\nExiting reranker CLI. Goodbye!")
            break
        except Exception as e:
            print(f"\n[Error]: {e}")


if __name__ == "__main__":
    main()
