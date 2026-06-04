from langchain_core.tools import tool
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.tools import DuckDuckGoSearchRun

search = DuckDuckGoSearchRun()


@tool
def web_search(query: str) -> str:
    """
    Search the web for current information.
    """

    return search.invoke(query)

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)

vector_store = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)


@tool
def search_documents(query: str) -> str:
    """
    Search the local PDF knowledge base.
    """

    docs = retriever.invoke(query)

    return "\n\n".join(
        doc.page_content[:500]
        for doc in docs
    )

print(search_documents.invoke(
    "What is LangChain?"
))

print("\n" + "=" * 80 + "\n")

print(web_search.invoke(
    "Latest LangChain news"
))