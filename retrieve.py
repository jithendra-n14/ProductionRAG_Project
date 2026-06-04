from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


# ==========================
# Load Embedding Model
# ==========================

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)


# ==========================
# Load Existing Chroma DB
# ==========================

vector_store = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)


# ==========================
# Query
# ==========================

query = "What is LangChain?"


# ==========================
# Similarity Search
# ==========================

retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,
        "fetch_k": 10
    }
)
results = retriever.invoke(query)

# ==========================
# Display Results
# ==========================

print(f"\nQuery: {query}")
print(f"\nRetrieved {len(results)} chunks")

for i, doc in enumerate(results, start=1):

    print("\n" + "=" * 80)
    print(f"Result {i}")
    print("=" * 80)

    print("\nSource:")
    print(doc.metadata.get("source", "Unknown"))

    print("\nPage:")
    print(doc.metadata.get("page", "Unknown"))

    print("\nContent Preview:")
    print(doc.page_content[:500])

    print("\n")