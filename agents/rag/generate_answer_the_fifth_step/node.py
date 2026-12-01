from typing import Any

from agents.rag.generate_answer_the_fifth_step.chain import generation_chain
from agents.rag.state import GraphState


def generate(state: GraphState) -> dict[str, Any]:
    print("---GENERATE---")
    question = state["question"]
    documents = state["documents"]

    generation = generation_chain.invoke({"context": documents, "question": question})
    return {
        "generation": generation,
        "generation_attempts": state.get("generation_attempts", 0) + 1,
    }
