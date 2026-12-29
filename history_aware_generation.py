# References:
# - Stack Overflow (create_history_aware_retriever + create_retrieval_chain + citations):
#   https://stackoverflow.com/questions/78411267/langchain-rag-with-history-and-citations
#   Why we use it: Rewrites follow-up questions referencing chat_history into standalone search queries before retrieval.
# - Medium (History-aware RAG with source attribution & ChromaDB):
#   https://medium.com/@smomoh96/building-a-rag-pipeline-with-source-attribution-and-history-aware-chat-using-langchain-and-chromadb-7ad070f7bfed
#   Why we use it: Preserves retrieved source context alongside conversational memory so citations remain accurate across turns.
# - Medium (Conversation History RAG): https://medium.com/@md.wasim3/lesson-15-conversation-history-rag-3daa75d545b6
#   Why we use it: Structures MessagesPlaceholder("chat_history") cleanly with HumanMessage and AIMessage turns.

from dotenv import load_dotenv
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama

from retrieval import get_hybrid_retriever

load_dotenv()

LLM_MODEL = "qwen2.5:1.5b"

# Reference (Stack Overflow): https://stackoverflow.com/questions/78411267/langchain-rag-with-history-and-citations
CONTEXTUALIZE_Q_SYSTEM_PROMPT = (
    "Given a chat history and the latest user question "
    "which might reference context in the chat history, "
    "formulate a standalone question which can be understood "
    "without the chat history. Do NOT answer the question, "
    "just reformulate it if needed and otherwise return it as is."
)

contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system", CONTEXTUALIZE_Q_SYSTEM_PROMPT),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])


def rewrite_query(user_question: str, chat_history: list, llm) -> str:
    """Rewrite a follow-up question into a standalone query when chat_history is non-empty."""
    if not chat_history:
        return user_question
    rewriter = contextualize_q_prompt | llm | StrOutputParser()
    rewritten = rewriter.invoke({"input": user_question, "chat_history": chat_history}).strip()
    return rewritten or user_question


def start_chat():
    retriever = get_hybrid_retriever(k=3)
    llm = ChatOllama(model=LLM_MODEL, temperature=0.1)

    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_q_prompt
    )

    qa_system_prompt = (
        "You are a helpful assistant for question-answering tasks. "
        "Provide a clear, detailed, and relevant paragraph (4-6 sentences) using only the retrieved context "
        "below, including supporting facts, dates, and details when available—avoid one-sentence replies "
        "when the context has more details. Cite the source file (and page if available). "
        'If you don\'t know the answer, say "I don\'t have enough information to answer that question based on the provided documents."\n\n'
        "{context}"
    )
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", qa_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

    chat_history = []

    print("=== History-Aware Hybrid RAG CLI (BM25 + Chroma + Ollama) ===")
    print("Ask me questions! Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            question = input("\nYour question > ").strip()

            if question.lower() in ["exit", "quit", "q"]:
                print("Goodbye!")
                break

            if not question:
                continue

            print(f"\n--- You asked: {question} ---")
            response = rag_chain.invoke({"input": question, "chat_history": chat_history})
            answer = response["answer"].strip()

            print(f"\nAnswer:\n{answer}")

            print("\n--- Sources & Citations ---")
            source_docs = response.get("context", [])[:5]
            if source_docs:
                for i, doc in enumerate(source_docs, 1):
                    source = doc.metadata.get("source", "Unknown Source")
                    page = doc.metadata.get("page")
                    location = f"{source}, page {page + 1}" if page is not None else source
                    print(f"[{i}] File: {location}")
            else:
                print("No matching source documents retrieved.")

            chat_history.extend([
                HumanMessage(content=question),
                AIMessage(content=answer),
            ])

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"\n[Error]: {e}")


if __name__ == "__main__":
    start_chat()