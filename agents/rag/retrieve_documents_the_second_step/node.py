from typing import Any

from agents.rag.retrieve_documents_the_second_step.retriever import retriever
from agents.rag.state import GraphState


def retrieve(state: GraphState) -> dict[str, Any]:
    print("---RETRIEVE---")
    question = state["question"]
    documents = retriever.invoke(question)
    return {"documents": documents, "question": question}
