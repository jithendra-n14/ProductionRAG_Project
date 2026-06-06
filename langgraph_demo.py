from typing import TypedDict

from dotenv import load_dotenv

from langgraph.graph import (
    StateGraph,
    START,
    END
)

from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate

from langchain_groq import ChatGroq

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.tools import DuckDuckGoSearchRun
from langsmith import traceable

# ==================================================
# Setup
# ==================================================

load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)


# ==================================================
# Router LLM
# ==================================================

router_prompt = ChatPromptTemplate.from_template(
    """
You are a routing assistant.

Decide which knowledge source is needed.

Options:

pdf
→ information from local research papers

web
→ recent news, current events,
live information

both
→ requires both local documents
and web information

Question:
{question}

Return ONLY one word:

pdf
web
both
"""
)

answer_prompt = ChatPromptTemplate.from_template(
    """
You are ResearchGPT.

Answer the user's question using ONLY
the provided context.

Guidelines:
- Be educational.
- Be concise.
- Synthesize information.
- Do not dump raw context.
- If information is insufficient,
  say so.

Question:
{question}

Context:
{context}

Answer:
"""
)
router_chain = router_prompt | llm
answer_chain = answer_prompt | llm

# ==================================================
# Web Search Tool
# ==================================================

search = DuckDuckGoSearchRun()


@tool
def web_search(query: str) -> str:
    """
    Search the web for current information.
    """

    return search.invoke(query)


# ==================================================
# PDF Retrieval Tool
# ==================================================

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
{doc.page_content[:500]}
"""
        )

    return "\n\n".join(results)


# ==================================================
# State
# ==================================================

class GraphState(TypedDict):

    question: str

    route: str

    context: str

    answer: str

# ==================================================
# Router Node
# ==================================================
@traceable(name="Router Node")
def router_node(state):

    question = state["question"]

    response = router_chain.invoke(
        {
            "question": question
        }
    )

    route = (
        response.content
        .strip()
        .lower()
        .replace(".", "")
    )

    print(f"\n[Router Node] → {route}")

    return {
        "route": route
    }


# ==================================================
# PDF Node
# ==================================================
@traceable(name="PDF Node")
def pdf_node(state):

    print("[PDF Node]")

    result = search_documents.invoke(
        {
            "query": state["question"]
        }
    )

    return {
        "context": result
    }


# ==================================================
# Web Node
# ==================================================
@traceable(name="Web Node")
def web_node(state):

    print("[Web Node]")

    result = web_search.invoke(
        {
            "query": state["question"]
        }
    )

    return {
    "context": result
}

# ==================================================
# Both Node
# ==================================================
@traceable(name="Both Node")
def both_node(state):

    print("[Both Node]")

    pdf_result = search_documents.invoke(
        {
            "query": state["question"]
        }
    )

    web_result = web_search.invoke(
        {
            "query": state["question"]
        }
    )

    combined = f"""
PDF RESULTS:

{pdf_result}

------------------------------------------------

WEB RESULTS:

{web_result}
"""

    return {
        "context": combined
    }

# ==================================================
# Router Decision
# ==================================================
@traceable(name="Answer Node")
def answer_node(state):

    print("[Answer Node]")

    response = answer_chain.invoke(
        {
            "question": state["question"],
            "context": state["context"]
        }
    )

    return {
        "answer": response.content
    }


def route_decision(state):

    return state["route"]


# ==================================================
# Build Graph
# ==================================================

graph = StateGraph(GraphState)

graph.add_node(
    "router",
    router_node
)

graph.add_node(
    "pdf",
    pdf_node
)

graph.add_node(
    "web",
    web_node
)

graph.add_node(
    "both",
    both_node
)

graph.add_node(
    "answer",
    answer_node
)

graph.add_edge(
    START,
    "router"
)

graph.add_conditional_edges(
    "router",
    route_decision,
    {
        "pdf": "pdf",
        "web": "web",
        "both": "both"
    }
)

graph.add_edge(
    "pdf",
    "answer"
)

graph.add_edge(
    "web",
    "answer"
)

graph.add_edge(
    "both",
    "answer"
)

graph.add_edge(
    "answer",
    END
)

app = graph.compile()


# ==================================================
# CLI
# ==================================================

print("\n========================================")
print(" ResearchGPT LangGraph v2 ")
print("========================================")
print("Type 'exit' to quit.\n")

while True:

    question = input("You: ")

    if question.lower() == "exit":

        print("\nGoodbye!\n")
        break

    result = app.invoke(
        {
            "question": question
        }
    )

    print("\nAnswer:\n")

    print(result["answer"])

    print("\n" + "=" * 70 + "\n")