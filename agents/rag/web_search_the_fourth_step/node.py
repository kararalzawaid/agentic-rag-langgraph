from typing import Any

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_tavily import TavilySearch

from agents.rag.state import GraphState

load_dotenv()
web_search_tool = TavilySearch(max_results=3)


def web_search(state: GraphState) -> dict[str, Any]:
    print("---WEB SEARCH---")
    question = state["question"]
    documents = state.get("documents", [])

    tavily_results = web_search_tool.invoke({"query": question})["results"]
    joined_results = "\n".join(result["content"] for result in tavily_results)
    documents = [*documents, Document(page_content=joined_results)]

    return {"documents": documents, "question": question}
