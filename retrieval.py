# References:
# - Stack Overflow (Hybrid Search with BM25Retriever + Chroma + EnsembleRetriever): https://stackoverflow.com/questions/79477745/bm25retriever-chromadb-hybrid-search-optimization-using-langchain
#   Why we use it: Rebuilds BM25 from persisted Chroma docs (db.get()) and merges exact keyword + semantic search via RRF.
# - Stack Overflow (Source metadata citations): https://stackoverflow.com/questions/76369038/getting-the-source-of-information-with-langchain
#   Why we use it: Extracts source file paths and page numbers from retrieved Document metadata for verifiable citations.
# - Stack Overflow (HuggingFaceEmbeddings): https://stackoverflow.com/questions/76647679/how-to-substitute-the-openaiembeddings-with-huggingface-on-langchain
#   Why we use it: Keeps query embeddings identical to ingestion.py (all-MiniLM-L6-v2) without OpenAI API costs.

from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from dotenv import load_dotenv

from ingestion import EMBEDDING_MODEL, PERSIST_DIRECTORY, get_embedding_model

load_dotenv()


def get_hybrid_retriever(vectorstore=None, k: int = 5):
    """Build hybrid retriever combining BM25 (from Chroma docs) and dense Chroma search."""
    # Reference (Stack Overflow - db.get() + BM25Retriever + EnsembleRetriever):
    # https://stackoverflow.com/questions/79477745/bm25retriever-chromadb-hybrid-search-optimization-using-langchain
    if vectorstore is None:
        vectorstore = Chroma(
            persist_directory=PERSIST_DIRECTORY,
            embedding_function=get_embedding_model(),
            collection_metadata={"hnsw:space": "cosine"},
        )

    data = vectorstore.get()
    documents = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(data["documents"], data["metadatas"])
    ]
    if not documents:
        raise ValueError("Vector store is empty. Run `python ingestion.py` first.")

    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    bm25_retriever = BM25Retriever.from_documents(documents)
    bm25_retriever.k = k

    return EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.4, 0.6],
    )


def retrieve_documents(query: str, retriever, k: int = 5):
    """Retrieve top-k candidate documents from the hybrid retriever."""
    return retriever.invoke(query)[:k]


def main():
    retriever = get_hybrid_retriever(k=5)

    print("=== Hybrid Document Retrieval CLI (BM25 + Chroma) ===")
    print("Type your question below. Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            query = input("\nQuery > ").strip()

            if query.lower() in ["exit", "quit", "q"]:
                print("Exiting retrieval CLI. Goodbye!")
                break

            if not query:
                continue

            relevant_docs = retrieve_documents(query, retriever, k=5)

            print(f"\nUser Query: {query}")
            print("--- Context ---")
            # Reference (Stack Overflow - source/page metadata citations):
            # https://stackoverflow.com/questions/76369038/getting-the-source-of-information-with-langchain
            for i, doc in enumerate(relevant_docs, 1):
                source = doc.metadata.get("source", "Unknown Source")
                page = doc.metadata.get("page")
                location = f"{source}, page {page + 1}" if page is not None else source
                print(f"[{i}] Source: {location}")
                print(f"{doc.page_content}\n")

        except KeyboardInterrupt:
            print("\nExiting retrieval CLI. Goodbye!")
            break
        except Exception as e:
            print(f"\n[Error]: {e}")


if __name__ == "__main__":
    main()