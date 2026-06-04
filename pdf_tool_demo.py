from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


# ==========================
# Embeddings
# ==========================

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)


# ==========================
# Load Vector Store
# ==========================

vector_store = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)


# ==========================
# Retriever
# ==========================

retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)


# ==========================
# Query
# ==========================

query = "What is LangChain?"


docs = retriever.invoke(query)


print("\nResults:\n")

for i, doc in enumerate(docs, start=1):

    print("=" * 60)

    print(f"Result {i}")

    print("\nSource:")
    print(doc.metadata.get("source"))

    print("\nPreview:")
    print(doc.page_content[:500])

    print()