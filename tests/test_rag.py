from pprint import pprint

from agents.rag.generate_answer_the_fifth_step.chain import generation_chain
from agents.rag.grade_documents_the_third_step.retrieval_chain import (
    GradeDocuments,
    retrieval_grader,
)
from agents.rag.retrieve_documents_the_second_step.retriever import retriever
from agents.rag.route_question_the_first_step.chain import RouteQuery, question_router
from agents.rag.validate_answer_the_sixth_step.hallucination_chain import (
    GradeHallucinations,
    hallucination_grader,
)


def test_retrieval_grader_answer_yes() -> None:
    question = "Who directed the first Harry Potter film?"
    docs = retriever.invoke(question)
    doc_txt = docs[1].page_content

    res: GradeDocuments = retrieval_grader.invoke(
        {"question": question, "document": doc_txt}
    )

    assert res.binary_score == "yes"


def test_retrieval_grader_answer_no() -> None:
    docs = retriever.invoke("Who directed the first Harry Potter film?")
    res: GradeDocuments = retrieval_grader.invoke(
        {"question": "how to make pizza", "document": docs[1].page_content}
    )

    assert res.binary_score == "no"


def test_generation_chain() -> None:
    question = "Who directed the first Harry Potter film?"
    docs = retriever.invoke(question)
    generation = generation_chain.invoke({"context": docs, "question": question})
    pprint(generation)
    assert generation


def test_hallucination_grader_answer_yes() -> None:
    question = "Who directed the first Harry Potter film?"
    docs = retriever.invoke(question)
    generation = generation_chain.invoke({"context": docs, "question": question})
    res: GradeHallucinations = hallucination_grader.invoke(
        {"documents": docs, "generation": generation}
    )

    assert res.binary_score


def test_hallucination_grader_answer_no() -> None:
    docs = retriever.invoke("Who directed the first Harry Potter film?")
    res: GradeHallucinations = hallucination_grader.invoke(
        {
            "documents": docs,
            "generation": "In order to make pizza we need to first start with the dough",
        }
    )

    assert not res.binary_score


def test_router_to_vectorstore() -> None:
    res: RouteQuery = question_router.invoke({"question": "Who directed the first Harry Potter film?"})
    assert res.datasource == "vectorstore"


def test_router_to_websearch() -> None:
    res: RouteQuery = question_router.invoke({"question": "how to make pizza"})
    assert res.datasource == "websearch"
