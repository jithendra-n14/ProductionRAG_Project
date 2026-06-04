from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()


# ==========================
# LLM
# ==========================

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)


# ==========================
# Embeddings
# ==========================

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)


# ==========================
# Load Chroma Database
# ==========================

vector_store = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)


# ==========================
# Retriever
# ==========================

retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 6,
        "fetch_k": 20
    }
)


# ==========================
# Prompt
# ==========================
prompt = ChatPromptTemplate.from_template(
    """
You are ResearchGPT, an expert AI research assistant.

Use the provided context to answer the user's question.

Guidelines:
- Explain concepts clearly.
- Write in an educational manner.
- Synthesize information from multiple sources.
- Do NOT simply repeat the context.
- If the answer is not found in the context, say:

"I could not find the answer in the provided documents."

Context:
{context}

Question:
{question}

Answer:
"""
)

# ==========================
# Chain
# ==========================

chain = prompt | llm


# ==========================
# CLI Loop
# ==========================

print("\n====================================")
print("      ResearchGPT v2 (RAG)")
print("====================================")
print("Type 'exit' to quit.\n")

while True:

    question = input("You: ")

    if question.lower() == "exit":
        print("\nGoodbye!\n")
        break

    # --------------------------
    # Retrieve Documents
    # --------------------------
    # --------------------------
    # Retrieve Documents
    # --------------------------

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

    # --------------------------
    # Generate Answer
    # --------------------------

    response = chain.invoke(
        {
            "context": context,
            "question": question
        }
    )

    # --------------------------
    # Output
    # --------------------------

    print("\nResearchGPT:\n")
    print(response.content)

    print("\nSources:")

    seen = set()

    for doc in docs:

        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")

        source_entry = f"{source} | Page {page}"

        if source_entry not in seen:
            print(f"- {source_entry}")
            seen.add(source_entry)

    print("\n" + "=" * 60 + "\n")