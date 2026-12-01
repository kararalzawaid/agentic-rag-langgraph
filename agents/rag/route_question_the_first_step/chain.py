from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


class RouteQuery(BaseModel):
    """Destination selected for a user question."""

    datasource: Literal["vectorstore", "websearch"] = Field(
        description="Choose vectorstore for indexed topics or websearch for everything else."
    )


llm = ChatOpenAI(model="gpt-6.2-sol")
structured_llm_router = llm.with_structured_output(RouteQuery)
route_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You route questions to a vectorstore or web search. "
            "The vectorstore covers the first three Harry Potter films: "
            "Philosopher’s Stone, Chamber of Secrets, and Prisoner of Azkaban. "
            "Use web search for questions outside this coverage.",
        ),
        ("human", "{question}"),
    ]
)

question_router = route_prompt | structured_llm_router
