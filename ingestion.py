# References:
# - Stack Overflow (HuggingFaceEmbeddings): https://stackoverflow.com/questions/76647679/how-to-substitute-the-openaiembeddings-with-huggingface-on-langchain
#   Why we use it: Runs dense embeddings locally (all-MiniLM-L6-v2) so ingestion avoids OpenAI 429 credit/quota limits.
# - Stack Overflow (DirectoryLoader + TextLoader): https://stackoverflow.com/questions/77755329/langchain-textloader-not-functioning-properly
#   Why we use it: Combines separate DirectoryLoader instances so .txt and .pdf files use their own loader classes.
# - Stack Overflow (TextLoader autodetect_encoding): https://stackoverflow.com/questions/76600384/unable-to-read-text-data-file-using-textloader-from-langchain-document-loaders-l
#   Why we use it: Prevents Windows cp1252 UnicodeDecodeError when reading UTF-8 text files (like Google.txt).
# - Stack Overflow (PDF loading & PyMuPDF OCR): https://stackoverflow.com/questions/76675978/how-can-i-use-langchain-document-loaders-pypdfloader-for-pdf-documents-uploade
#   Why we use it: Preserves page-level PDF metadata (source + page number) needed for citations.
# - Stack Overflow (Multipage PDF OCR): https://stackoverflow.com/questions/62429161/ocr-a-multipage-pdf-in-python
#   Why we use it: Renders empty/scanned PDF pages with PyMuPDF so RapidOCR extracts text when digital text is absent.
# - Medium (Multimodal PDF images & tables): https://medium.com/@ashwindevelops/rag-with-images-and-tables-enhancing-retrieval-augmented-generation-for-multimodal-content-a18da39571d5
#   Why we use it: Guides handling non-text/scanned PDF pages alongside text extraction in the RAG pipeline.

import os
import pymupdf
from langchain_community.document_loaders import TextLoader, DirectoryLoader, PyMuPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

PERSIST_DIRECTORY = "db/chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_embedding_model():
    """Return the shared HuggingFace embedding model."""
    # Reference (Stack Overflow): https://stackoverflow.com/questions/76647679/how-to-substitute-the-openaiembeddings-with-huggingface-on-langchain
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
    )


def _apply_ocr_to_empty_pages(pdf_docs):
    """Run RapidOCR fallback on scanned PDF pages where PyMuPDF extracted empty text."""
    # Reference (Stack Overflow): https://stackoverflow.com/questions/62429161/ocr-a-multipage-pdf-in-python
    ocr_engine = None
    open_pdfs = {}
    try:
        for doc in pdf_docs:
            if doc.page_content.strip():
                continue
            source = doc.metadata.get("source")
            page_num = doc.metadata.get("page")
            if not source or page_num is None:
                continue
            if ocr_engine is None:
                from rapidocr_onnxruntime import RapidOCR
                ocr_engine = RapidOCR()
            if source not in open_pdfs:
                open_pdfs[source] = pymupdf.open(source)
            pix = open_pdfs[source][page_num].get_pixmap(dpi=200)
            ocr_result, _ = ocr_engine(pix.tobytes("png"))
            if ocr_result:
                doc.page_content = "\n".join(line[1] for line in ocr_result)
    finally:
        for pdf_doc in open_pdfs.values():
            pdf_doc.close()
    return pdf_docs


def load_documents(docs_path="docs"):
    """Load all .txt and .pdf files from the docs directory."""
    print(f"Loading documents from {docs_path}...")

    if not os.path.exists(docs_path):
        raise FileNotFoundError(
            f"The directory {docs_path} does not exist. Please create it and add your company files."
        )

    # Reference (Stack Overflow - DirectoryLoader + encoding): https://stackoverflow.com/questions/77755329/langchain-textloader-not-functioning-properly
    # Reference (Stack Overflow - autodetect_encoding): https://stackoverflow.com/questions/76600384/unable-to-read-text-data-file-using-textloader-from-langchain-document-loaders-l
    txt_loader = DirectoryLoader(
        path=docs_path,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8-sig", "autodetect_encoding": True},
    )
    pdf_loader = DirectoryLoader(
        path=docs_path,
        glob="**/*.pdf",
        loader_cls=PyMuPDFLoader,
    )

    pdf_docs = _apply_ocr_to_empty_pages(pdf_loader.load())
    documents = txt_loader.load() + pdf_docs

    if len(documents) == 0:
        raise FileNotFoundError(
            f"No .txt or .pdf files found in {docs_path}. Please add your company documents."
        )

    for i, doc in enumerate(documents[:2]):
        print(f"\nDocument {i + 1}:")
        print(f"  Source: {doc.metadata['source']}")
        print(f"  Content length: {len(doc.page_content)} characters")
        print(f"  Content preview: {doc.page_content[:100]}...")
        print(f"  metadata: {doc.metadata}")

    return documents


def split_documents(documents, chunk_size=1000, chunk_overlap=100):
    """Split documents into smaller chunks with overlap."""
    print("Splitting documents into chunks...")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = text_splitter.split_documents(documents)

    if chunks:
        for i, chunk in enumerate(chunks[:5]):
            print(f"\n--- Chunk {i + 1} ---")
            print(f"Source: {chunk.metadata['source']}")
            print(f"Length: {len(chunk.page_content)} characters")
            print("Content:")
            print(chunk.page_content)
            print("-" * 50)

        if len(chunks) > 5:
            print(f"\n... and {len(chunks) - 5} more chunks")

    return chunks


def create_vector_store(chunks, persist_directory=PERSIST_DIRECTORY):
    """Create and persist ChromaDB vector store."""
    print("Creating embeddings and storing in ChromaDB...")

    embedding_model = get_embedding_model()

    print("--- Creating vector store ---")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"},
    )
    print("--- Finished creating vector store ---")
    print(f"Vector store created and saved to {persist_directory}")
    return vectorstore


def ensure_vectorstore(docs_path="docs", persist_directory=PERSIST_DIRECTORY):
    """Load persisted Chroma vector store or build it from docs_path if missing/empty."""
    if os.path.exists(persist_directory) and os.listdir(persist_directory):
        vectorstore = Chroma(
            persist_directory=persist_directory,
            embedding_function=get_embedding_model(),
            collection_metadata={"hnsw:space": "cosine"},
        )
        if vectorstore._collection.count() > 0:
            return vectorstore

    if not os.path.exists(docs_path):
        return None

    documents = load_documents(docs_path)
    chunks = split_documents(documents)
    return create_vector_store(chunks, persist_directory)


def ingest_file(file_path: str, display_source: str | None = None, vectorstore=None, persist_directory=PERSIST_DIRECTORY):
    """Load a single .pdf or .txt file (with OCR fallback), split it, and add chunks to Chroma."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        docs = _apply_ocr_to_empty_pages(PyMuPDFLoader(file_path).load())
    else:
        docs = TextLoader(file_path, encoding="utf-8-sig", autodetect_encoding=True).load()

    if display_source:
        for doc in docs:
            doc.metadata["source"] = display_source

    chunks = split_documents(docs)
    if vectorstore is None:
        vectorstore = create_vector_store(chunks, persist_directory)
    else:
        vectorstore.add_documents(chunks)
    return len(chunks), vectorstore


def main():
    """Main ingestion pipeline."""
    print("=== RAG Document Ingestion Pipeline ===\n")

    docs_path = "docs"

    if os.path.exists(PERSIST_DIRECTORY) and os.listdir(PERSIST_DIRECTORY):
        vectorstore = Chroma(
            persist_directory=PERSIST_DIRECTORY,
            embedding_function=get_embedding_model(),
            collection_metadata={"hnsw:space": "cosine"},
        )
        count = vectorstore._collection.count()
        if count > 0:
            print(f"Loaded existing vector store with {count} documents")
            return vectorstore
        print("Existing vector store is empty. Re-initializing...\n")
    else:
        print("Persistent directory does not exist. Initializing vector store...\n")

    documents = load_documents(docs_path)
    chunks = split_documents(documents)
    vectorstore = create_vector_store(chunks, PERSIST_DIRECTORY)

    print("\nIngestion complete! Documents are now ready for RAG queries.")
    return vectorstore


if __name__ == "__main__":
    main()
