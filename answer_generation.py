# Local answer generation pipeline using LangChain LCEL, Ollama, and metadata citations

import argparse

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama
from dotenv import load_dotenv

from retrieval import get_hybrid_retriever, get_vectorstore, retrieve_documents

load_dotenv()

LLM_MODEL = "qwen2.5:1.5b"
REFUSAL_MESSAGE = "I don't have enough information to answer that question based on the provided documents."

qa_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful assistant. Answer the user's question in a clear, relevant paragraph (4-6 sentences) "
        "using ONLY the retrieved context below, including supporting facts, policy rules, dates, and source/page "
        "citations. If the user asks a broad or overview question, summarize the relevant policies or facts shown "
        "in the retrieved passages and cite their source files and pages. Only if the retrieved passages contain no "
        f'relevant information to answer the question, say "{REFUSAL_MESSAGE}"\n\n'
        "Context:\n{context}",
    ),
    MessagesPlaceholder("chat_history"),
    (
        "human",
        "Question: {question}\n\n"
        "Answer using only the relevant details and citations from the context above.",
    ),
])


def get_llm(model_name: str = LLM_MODEL, temperature: float = 0.1):
    """Return the local Ollama chat model (optional OpenAI fallback commented below)."""
    return ChatOllama(model=model_name, temperature=temperature)
    # from langchain_openai import ChatOpenAI
    # return ChatOpenAI(model="gpt-4o")


def format_docs(docs) -> str:
    formatted = []
    for doc in docs:
        source = doc.metadata.get("source", "Unknown Source")
        page = doc.metadata.get("page")
        location = f"{source}, page {page + 1}" if page is not None else source
        formatted.append(f"[{location}]\n{doc.page_content}")
    return "\n\n".join(formatted)


def extract_citations(docs) -> list[dict]:
    """Extract source file path, 1-based page location, and snippet preview from docs."""
    # Normalize metadata into display-ready citations (1-based page index)
    citations = []
    for doc in docs:
        source = doc.metadata.get("source", "Unknown Source")
        page = doc.metadata.get("page")
        location = f"{source}, page {page + 1}" if page is not None else source
        snippet = doc.page_content[:300] + ("..." if len(doc.page_content) > 300 else "")
        citations.append({"location": location, "snippet": snippet})
    return citations


def generate_answer(query: str, docs, llm, chat_history: list | None = None) -> str:
    """Refuse deterministically when docs is empty; otherwise generate a grounded answer."""
    if not docs:
        return REFUSAL_MESSAGE
    chain = qa_prompt | llm | StrOutputParser()
    answer = chain.invoke({
        "context": format_docs(docs),
        "question": query,
        "chat_history": chat_history or [],
    })
    return answer.strip()


def main():
    parser = argparse.ArgumentParser(description="Ask questions over ingested documents with citations.")
    parser.add_argument("-q", "--query", default=None, help="Run a single question non-interactively.")
    args, _ = parser.parse_known_args()

    vectorstore = get_vectorstore()
    retriever = get_hybrid_retriever(vectorstore=vectorstore, k=5)
    llm = get_llm()

    if args.query:
        relevant_docs = retrieve_documents(args.query, retriever, k=5, vectorstore=vectorstore)
        answer = generate_answer(args.query, relevant_docs, llm)
        citations = extract_citations(relevant_docs)
        print("\n--- Answer ---")
        print(answer)
        print("\n--- Sources & Citations ---")
        if citations:
            for i, citation in enumerate(citations, 1):
                print(f"[{i}] File: {citation['location']}")
        else:
            print("No matching source documents found.")
        return

    print("=== Local Hybrid RAG Q&A CLI (BM25 + Chroma + Ollama) ===")
    print("Type your question below. Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            query = input("\nAsk a question > ").strip()

            if query.lower() in ["exit", "quit", "q"]:
                print("Exiting chat. Goodbye!")
                break

            if not query:
                continue

            print("Searching documents and generating answer...")
            relevant_docs = retrieve_documents(query, retriever, k=5, vectorstore=vectorstore)
            answer = generate_answer(query, relevant_docs, llm)
            citations = extract_citations(relevant_docs)

            print("\n--- Answer ---")
            print(answer)

            print("\n--- Sources & Citations ---")
            if citations:
                for i, citation in enumerate(citations, 1):
                    print(f"[{i}] File: {citation['location']}")
            else:
                print("No matching source documents found.")

        except KeyboardInterrupt:
            print("\nExiting chat. Goodbye!")
            break
        except Exception as e:
            print(f"\n[Error]: {e}")


if __name__ == "__main__":
    main()
