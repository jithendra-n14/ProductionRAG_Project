from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

from langchain_core.messages import (
    HumanMessage,
    AIMessage
)

load_dotenv()


# ==================================
# LLM
# ==================================

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)


# ==================================
# Embeddings
# ==================================

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)


# ==================================
# Vector Store
# ==================================

vector_store = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)


# ==================================
# Retriever
# ==================================

retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 6,
        "fetch_k": 20
    }
)


# ==================================
# Query Rewriter Prompt
# ==================================

rewrite_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a query rewriting assistant.

Convert follow-up questions into standalone search queries.

Use the conversation history when necessary.

Return ONLY the rewritten query.
            """
        ),

        MessagesPlaceholder("chat_history"),

        (
            "human",
            "{question}"
        )
    ]
)

rewrite_chain = rewrite_prompt | llm


# ==================================
# Main RAG Prompt
# ==================================

rag_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a query rewriting assistant.

Your job is to rewrite follow-up questions into
standalone search queries.

Rules:
- Preserve technical terms exactly.
- Do not invent information.
- Do not guess meanings.
- If the question is already standalone,
  return it unchanged.
- Use chat history only when needed to resolve references such as:
  "it", "its", "they", "those", "them".

Return ONLY the rewritten query."""
        ),

        MessagesPlaceholder("chat_history"),

        (
            "human",
            """
Context:
{context}

Question:
{question}
            """
        )
    ]
)

rag_chain = rag_prompt | llm


# ==================================
# Memory
# ==================================

chat_history = []


# ==================================
# CLI
# ==================================

print("\n==========================================")
print(" ResearchGPT v4 - History Aware RAG ")
print("==========================================")
print("Type 'exit' to quit.\n")


while True:

    question = input("You: ")

    if question.lower() == "exit":
        print("\nGoodbye!\n")
        break

    # ==================================
    # Rewrite Query
    # ==================================

    rewrite_response = rewrite_chain.invoke(
        {
            "chat_history": chat_history,
            "question": question
        }
    )

    search_query = rewrite_response.content

    print("\nSearch Query:")
    print(search_query)

    # ==================================
    # Retrieve Docs
    # ==================================

    docs = retriever.invoke(search_query)

    context_parts = []

    for doc in docs:

        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")

        context_parts.append(
            f"""
SOURCE: {source}
PAGE: {page}

CONTENT:
{doc.page_content}
"""
        )

    context = "\n\n".join(context_parts)

    # ==================================
    # Generate Answer
    # ==================================

    response = rag_chain.invoke(
        {
            "chat_history": chat_history,
            "context": context,
            "question": question
        }
    )

    # ==================================
    # Display Answer
    # ==================================

    print("\nResearchGPT:\n")
    print(response.content)

    # ==================================
    # Sources
    # ==================================

    print("\nSources:")

    seen = set()

    for doc in docs:

        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")

        source_entry = f"{source} | Page {page}"

        if source_entry not in seen:
            print(f"- {source_entry}")
            seen.add(source_entry)

    # ==================================
    # Update Memory
    # ==================================

    chat_history.append(
        HumanMessage(content=question)
    )

    chat_history.append(
        AIMessage(content=response.content)
    )

    print("\n" + "=" * 60 + "\n")