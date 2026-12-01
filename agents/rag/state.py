from typing import Any, TypedDict


class GraphState(TypedDict, total=False):
    """Data passed between nodes during one graph run."""

    question: str
    generation: str
    generation_attempts: int
    web_search: bool
    documents: list[Any]
