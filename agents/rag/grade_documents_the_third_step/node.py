from typing import Any

from agents.rag.grade_documents_the_third_step.retrieval_chain import retrieval_grader
from agents.rag.state import GraphState


def grade_documents(state: GraphState) -> dict[str, Any]:
    print("---CHECK DOCUMENT RELEVANCE TO QUESTION---")
    question = state["question"]
    documents = state["documents"]

    filtered_docs = []
    web_search = False
    for document in documents:
        score = retrieval_grader.invoke(
            {"question": question, "document": document.page_content}
        )
        if score.binary_score.lower() == "yes":
            print("---GRADE: DOCUMENT RELEVANT---")
            filtered_docs.append(document)
        else:
            print("---GRADE: DOCUMENT NOT RELEVANT---")
            web_search = True

    return {
        "documents": filtered_docs,
        "question": question,
        "web_search": web_search,
    }
