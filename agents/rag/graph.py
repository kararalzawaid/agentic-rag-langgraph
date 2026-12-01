from dotenv import load_dotenv
from langgraph.graph import END, StateGraph

from agents.rag.consts import (
    GENERATE,
    GRADE_DOCUMENTS,
    INSUFFICIENT_EVIDENCE,
    RETRIEVE,
    WEBSEARCH,
)
from agents.rag.generate_answer_the_fifth_step.node import generate
from agents.rag.grade_documents_the_third_step.node import grade_documents
from agents.rag.retrieve_documents_the_second_step.node import retrieve
from agents.rag.route_question_the_first_step.chain import RouteQuery, question_router
from agents.rag.validate_answer_the_sixth_step.answer_chain import answer_grader
from agents.rag.validate_answer_the_sixth_step.hallucination_chain import (
    hallucination_grader,
)
from agents.rag.state import GraphState
from agents.rag.web_search_the_fourth_step.node import web_search

load_dotenv()

MAX_GENERATION_ATTEMPTS = 3
GRAPH_RECURSION_LIMIT = 16


def route_question(state: GraphState) -> str:
    print("---ROUTE QUESTION---")
    source: RouteQuery = question_router.invoke({"question": state["question"]})
    return WEBSEARCH if source.datasource == WEBSEARCH else RETRIEVE


def decide_to_generate(state: GraphState) -> str:
    print("---ASSESS GRADED DOCUMENTS---")
    return WEBSEARCH if state["web_search"] else GENERATE


def grade_generation(state: GraphState) -> str:
    answer = state["generation"]
    last_attempt = state["generation_attempts"] >= MAX_GENERATION_ATTEMPTS

    # 1. Do the documents support the answer?
    print("---CHECK HALLUCINATIONS---")
    grounding = hallucination_grader.invoke(
        {"documents": state["documents"], "generation": answer}
    )

    if not grounding.binary_score:
        print("---DECISION: GENERATION IS NOT GROUNDED---")
        if last_attempt:
            return "attempts exhausted"
        return "not supported"  # Generate again with the same documents

    # 2. Does the answer address the question?
    print("---DECISION: GENERATION IS GROUNDED---")
    usefulness = answer_grader.invoke(
        {"question": state["question"], "generation": answer}
    )
    if usefulness.binary_score:
        return "useful"

    if last_attempt:
        return "attempts exhausted"

    return "not useful"  # Search the web, then generate again


def insufficient_evidence(state: GraphState) -> dict[str, str]:
    return {
        "generation": "I could not find enough reliable information to answer this question."
    }


workflow = StateGraph(GraphState)
workflow.add_node(RETRIEVE, retrieve)
workflow.add_node(GRADE_DOCUMENTS, grade_documents)
workflow.add_node(GENERATE, generate)
workflow.add_node(WEBSEARCH, web_search)
workflow.add_node(INSUFFICIENT_EVIDENCE, insufficient_evidence)

workflow.set_conditional_entry_point(
    route_question,
    {WEBSEARCH: WEBSEARCH, RETRIEVE: RETRIEVE},
)
workflow.add_edge(RETRIEVE, GRADE_DOCUMENTS)
workflow.add_conditional_edges(
    GRADE_DOCUMENTS,
    decide_to_generate,
    {WEBSEARCH: WEBSEARCH, GENERATE: GENERATE},
)
workflow.add_conditional_edges(
    GENERATE,
    grade_generation,
    {
        "not supported": GENERATE,
        "useful": END,
        "not useful": WEBSEARCH,
        "attempts exhausted": INSUFFICIENT_EVIDENCE,
    },
)
workflow.add_edge(WEBSEARCH, GENERATE)
workflow.add_edge(INSUFFICIENT_EVIDENCE, END)

app = workflow.compile().with_config(recursion_limit=GRAPH_RECURSION_LIMIT)

if __name__ == "__main__":
    app.get_graph().draw_mermaid_png(output_file_path="graph.png")
