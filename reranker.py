from langchain_chroma import Chroma
from langchain_classic.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from dotenv import load_dotenv

from retrieval import get_hybrid_retriever

load_dotenv()

PERSIST_DIRECTORY = "db/chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "BAAI/bge-reranker-base"
LLM_MODEL = "qwen2.5:1.5b"


def get_reranker(model_name: str = RERANKER_MODEL, top_n: int = 5):
    """Initialize local Cross-Encoder reranker compressor."""
    cross_encoder = HuggingFaceCrossEncoder(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
    )
    return CrossEncoderReranker(model=cross_encoder, top_n=top_n)


def rerank_documents(query: str, documents, compressor):
    """Rerank retrieved candidate documents using CrossEncoderReranker."""
    if not documents:
        return []
    return list(compressor.compress_documents(documents, query))


def main():
    ensemble_retriever = get_hybrid_retriever(k=10)
    compressor = get_reranker(top_n=5)

    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=ensemble_retriever,
    )

    llm = ChatOllama(model=LLM_MODEL, temperature=0.1)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a helpful assistant. Provide a clear, detailed, and relevant paragraph (4-6 sentences) "
            "strictly based on the following reranked context, including supporting facts, dates, and details "
            "when available—avoid one-sentence replies when the context contains more information. Cite the source "
            "file (and page if available). If the answer is not in the context, "
            'say "I don\'t have enough information to answer that question based on the provided documents."',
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
            relevant_docs = compression_retriever.invoke(query)
            answer = chain.invoke({"context": format_docs(relevant_docs), "question": query})

            print("\n--- Reranked Answer ---")
            print(answer.strip())

            print("\n--- Reranked Sources & Citations ---")
            if relevant_docs:
                for i, doc in enumerate(relevant_docs, 1):
                    source = doc.metadata.get("source", "Unknown Source")
                    page = doc.metadata.get("page")
                    location = f"{source}, page {page + 1}" if page is not None else source
                    print(f"[{i}] File: {location}")
            else:
                print("No matching source documents retrieved.")

        except KeyboardInterrupt:
            print("\nExiting reranker CLI. Goodbye!")
            break
        except Exception as e:
            print(f"\n[Error]: {e}")


if __name__ == "__main__":
    main()
