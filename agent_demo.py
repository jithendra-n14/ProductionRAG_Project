from dotenv import load_dotenv

from langchain_core.tools import tool
from langchain_groq import ChatGroq

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.tools import DuckDuckGoSearchRun

from langgraph.prebuilt import create_react_agent


load_dotenv()


# ==================================
# LLM
# ==================================

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)


# ==================================
# Web Search Tool
# ==================================

search = DuckDuckGoSearchRun()


@tool
def web_search(query: str) -> str:
    """
    Search the web for current information.
    Use this tool when the question requires
    recent or real-time information.
    """

    return search.invoke(query)


# ==================================
# PDF Retrieval Tool
# ==================================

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
        "k": 4,
        "fetch_k": 10
    }
)


@tool
def search_documents(query: str) -> str:
    """
    Search the local PDF knowledge base.

    Use this tool for:
    - LangChain concepts
    - RAG concepts
    - Attention mechanisms
    - Research papers
    - Information stored in local PDFs
    """

    docs = retriever.invoke(query)

    results = []

    for doc in docs:

        source = doc.metadata.get(
            "source",
            "Unknown"
        )

        page = doc.metadata.get(
            "page",
            "Unknown"
        )

        results.append(
            f"""
SOURCE: {source}
PAGE: {page}

CONTENT:
{doc.page_content[:1000]}
"""
        )

    return "\n\n".join(results)


# ==================================
# Agent
# ==================================

agent = create_react_agent(
    model=llm,
    tools=[
        search_documents,
        web_search
    ]
)


# ==================================
# CLI
# ==================================

print("\n======================================")
print(" ResearchGPT v7 - Agentic Assistant ")
print("======================================")
print("Type 'exit' to quit.\n")


while True:

    question = input("You: ")

    if question.lower() == "exit":
        print("\nGoodbye!\n")
        break

    try:

        response = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": question
                    }
                ]
            }
        )

        print("\nResearchGPT:\n")

        print(
            response["messages"][-1].content
        )

        print("\n" + "=" * 70 + "\n")

    except Exception as e:

        print("\nError:")
        print(e)