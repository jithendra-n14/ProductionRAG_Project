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

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)

vector_store = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 6,
        "fetch_k": 20
    }
)

MessagesPlaceholder("chat_history")

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are ResearchGPT, an expert AI research assistant.

Use the provided context to answer the user's question.

Guidelines:
- Explain concepts clearly.
- Be educational.
- Use the retrieved context.
- If the answer is not present in the context, say so.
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

chain = prompt | llm

chat_history = []

print("\n====================================")
print(" ResearchGPT v3 - Conversational RAG ")
print("====================================")
print("Type 'exit' to quit.\n")

while True:

    question = input("You: ")

    if question.lower() == "exit":
        print("\nGoodbye!\n")
        break

    docs = retriever.invoke(question)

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


    response = chain.invoke(
        {
            "chat_history": chat_history,
            "context": context,
            "question": question
        }
    )

    print("\nResearchGPT:\n")
    print(response.content)

    chat_history.append(
        HumanMessage(content=question)
    )

    chat_history.append(
        AIMessage(content=response.content)
    )

    print("\nSources:")

    seen = set()

    for doc in docs:

        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")

        entry = f"{source} | Page {page}"

        if entry not in seen:
            print(f"- {entry}")
            seen.add(entry)

    print("\n" + "=" * 60 + "\n")

