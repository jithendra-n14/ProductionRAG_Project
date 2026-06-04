from langchain_community.tools import DuckDuckGoSearchRun


search = DuckDuckGoSearchRun()

result = search.invoke(
    "latest LangChain news"
)

print(result)