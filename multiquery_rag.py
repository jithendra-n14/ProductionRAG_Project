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
# Query Rewriter
# ==================================

rewrite_prompt = ChatPromptTemplate.from_messages(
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
  it, its, they, them, those.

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
# Multi Query Generator
# ==================================

query_generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
Generate 4 diverse search queries.

Each query should explore a different aspect:

- Definition
- How it works
- Components
- Benefits or applications

Return one query per line.
No numbering.
No explanations.
            """
        ),

        (
            "human",
            "{question}"
        )
    ]
)

query_generation_chain = query_generation_prompt | llm


# ==================================
# Main RAG Prompt
# ==================================

rag_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are ResearchGPT, an expert AI research assistant.

Use the provided context to answer the user's question.

Guidelines:
- Explain concepts clearly.
- Be educational.
- Synthesize information from multiple sources.
- Do not simply repeat the context.
- If the answer is not found in the context, say:

'I could not find the answer in the provided documents.'
            """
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

print("\n================================================")
print(" ResearchGPT v5 - MultiQuery Conversational RAG ")
print("================================================")
print("Type 'exit' to quit.\n")


while True:

    question = input("You: ")

    if question.lower() == "exit":
        print("\nGoodbye!\n")
        break

    # ==================================
    # History-Aware Rewrite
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
    # Generate Multiple Queries
    # ==================================

    multi_query_response = query_generation_chain.invoke(
        {
            "question": search_query
        }
    )

    queries = [
        q.strip()
        for q in multi_query_response.content.split("\n")
        if q.strip()
    ]

    print("\nGenerated Queries:")

    for q in queries:
        print(f"- {q}")

    # ==================================
    # Retrieve Documents
    # ==================================

    all_docs = []

    for q in queries:

        retrieved_docs = retriever.invoke(q)

        all_docs.extend(retrieved_docs)

    # ==================================
    # Deduplicate Docs
    # ==================================

    unique_docs = {}

    for doc in all_docs:

        key = (
            doc.metadata.get("source"),
            doc.metadata.get("page")
        )

        unique_docs[key] = doc

    docs = list(unique_docs.values())

    print(f"\nRetrieved {len(docs)} unique chunks")

    # ==================================
    # Build Context
    # ==================================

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

    print("\n" + "=" * 70 + "\n")