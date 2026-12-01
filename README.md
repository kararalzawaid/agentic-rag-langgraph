# Advanced RAG with LangGraph

This repository contains a small, explicit retrieval-augmented generation (RAG) system built with Python, LangChain, and LangGraph.

The goal is not to hide the workflow behind a single agent abstraction. Each stage is visible in the graph, has one responsibility, and can be tested independently. A question is routed to either a local vector store or web search, the retrieved material is graded, an answer is generated, and the answer is checked before the graph finishes.

## What this project demonstrates

- Structured model output for routing and grading decisions
- Chroma-based vector retrieval
- Web-search fallback through Tavily
- A LangGraph state machine with conditional edges and loops
- Separate LLM chains and graph nodes
- Unit-style tests for the individual chains
- A project structure organized by workflow step rather than by framework concept

This is a workflow, not six independent autonomous agents. In this codebase, a node is a Python function that reads and updates graph state. A chain is a reusable LangChain runnable, usually a prompt, model, and output parser or structured-output model.

## How the graph works

```mermaid
flowchart TD
    A[User question] --> B[Route question]
    B -->|vectorstore| C[Retrieve documents]
    B -->|websearch| F[Web search]
    C --> D[Grade documents]
    D -->|relevant| E[Generate answer]
    D -->|missing or irrelevant context| F
    F --> E
    E --> G[Validate answer]
    G -->|grounded and useful| H[Return answer]
    G -->|not grounded| E
    G -->|does not answer question| F
    G -->|third attempt fails validation| I[Return insufficient evidence message]
```

[![LangGraph workflow](graph.png)](graph.png)

### 1. Route the question

`agents/rag/route_question_the_first_step/chain.py` contains a structured-output chain. The model chooses one of two destinations:

```text
vectorstore
websearch
```

Questions about the indexed material are sent to Chroma. Other questions go directly to web search.

The result is represented by the `RouteQuery` Pydantic model, so the graph receives a constrained value instead of parsing free-form text.

### 2. Retrieve documents

`agents/rag/retrieve_documents_the_second_step/node.py` is the graph node. It reads `question` from state and invokes the retriever.

`agents/rag/retrieve_documents_the_second_step/retriever.py` opens the local Chroma collection. The source URLs and chunking settings live in the top-level [ingest.py](ingest.py) script.

The node returns the retrieved documents to the graph:

```text
question → documents
```

### 3. Grade the documents

`agents/rag/grade_documents_the_third_step/retrieval_chain.py` contains the LLM chain that grades one document against the question.

`agents/rag/grade_documents_the_third_step/node.py` applies that chain to every retrieved document. Relevant documents are kept. If any document is irrelevant, the node sets `web_search=True`, which causes the graph to use the web-search branch.

### 4. Search the web when needed

`agents/rag/web_search_the_fourth_step/node.py` calls Tavily and converts the returned results into LangChain `Document` objects. Those documents are added to the graph state before generation.

This is a fallback, not a replacement for the local knowledge base.

### 5. Generate the answer

`agents/rag/generate_answer_the_fifth_step/chain.py` contains the question-answering prompt and `ChatOpenAI` model.

`agents/rag/generate_answer_the_fifth_step/node.py` passes the question and documents to that chain and stores the generated answer in state.

### 6. Validate the answer

The validation chains live in `agents/rag/validate_answer_the_sixth_step/`:

- `hallucination_chain.py` checks whether the answer is supported by the supplied documents.
- `answer_chain.py` checks whether the answer actually addresses the question.

If the answer is unsupported, the graph tries generation again. If the answer is grounded but misses the question, the graph searches the web before trying again. Each run allows at most three generation attempts, including the initial attempt. If the third answer fails either check, the graph returns an insufficient-evidence message.

## State

`agents/rag/state.py` defines the data passed between nodes:

```python
class GraphState(TypedDict, total=False):
    question: str
    generation: str
    web_search: bool
    documents: list[Any]
```

State belongs to one graph execution. Nodes do not communicate through global variables; they read the current state and return updates that LangGraph merges into it.

For example:

```text
Initial state:
question

After retrieval:
question + documents

After grading:
question + documents + web_search

After generation:
question + documents + web_search + generation
```

The graph is compiled in `agents/rag/graph.py` and exported as `app`.

## Project structure

```text
agents/
└── rag/
    ├── route_question_the_first_step/
    │   └── chain.py
    ├── retrieve_documents_the_second_step/
    │   ├── node.py
    │   └── retriever.py
    ├── grade_documents_the_third_step/
    │   ├── node.py
    │   └── retrieval_chain.py
    ├── web_search_the_fourth_step/
    │   └── node.py
    ├── generate_answer_the_fifth_step/
    │   ├── node.py
    │   └── chain.py
    ├── validate_answer_the_sixth_step/
    │   ├── answer_chain.py
    │   └── hallucination_chain.py
    ├── graph.py
    ├── state.py
    └── consts.py
tests/
└── test_rag.py
main.py
pyproject.toml
uv.lock
```

The dependency direction is intentional:

```text
graph → node → chain or external service
```

Chains should not import graph nodes. Nodes coordinate state; chains perform focused model operations.

## Requirements

- Python 3.12 or newer
- [`uv`](https://docs.astral.sh/uv/)
- An OpenAI API key
- A Tavily API key for web search
- Optional LangSmith credentials for tracing

The project uses hosted models. It does not run an LLM locally, so a GPU is not required.

## Setup

Clone the repository and install the locked dependencies:

```bash
git clone https://github.com/kararalzawaid/agentic-rag-langgraph.git
cd agentic-rag-langgraph
uv sync
```

Create a local `.env` file. Never commit this file:

```env
OPENAI_API_KEY=your-openai-key
TAVILY_API_KEY=your-tavily-key
USER_AGENT=agentic-rag-langgraph

# Optional LangSmith tracing
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-langsmith-key
LANGSMITH_PROJECT=advanced-rag
```

## Build the index first

After configuring `.env`, run ingestion from the repository root before running the demo or tests.

```bash
uv run python ingest.py
```

## Running the graph

Run the example in `main.py`:

```bash
uv run python main.py
```

The example asks who directed the first Harry Potter film and prints the final graph state, including the generated answer and retrieved documents.

## Running tests

```bash
uv run pytest -v
```

The tests exercise:

- relevant and irrelevant document grading
- answer generation
- grounded and ungrounded answer detection
- vector-store and web-search routing

These tests call external model APIs, so they require valid environment variables and incur normal provider costs.

## Formatting

```bash
uv run black .
```

## Local vector store

The local Chroma database lives under `.chroma/`, which Git ignores. The configured sources are official pages for the first three Harry Potter films:

- [Philosopher’s Stone (Sorcerer’s Stone in the US)](https://www.harrypotter.com/discover/films/harry-potter-and-the-philosophers-stone)
- [Chamber of Secrets](https://www.harrypotter.com/discover/films/harry-potter-and-the-chamber-of-secrets)
- [Prisoner of Azkaban](https://www.harrypotter.com/discover/films/harry-potter-and-the-prisoner-of-azkaban)

The ingestion command fetches these pages and writes their embeddings to `rag-chroma`. The graph opens that collection at startup and embeds each question at query time. Rerunning ingestion updates identical chunks in place. To replace the corpus or migrate an index built before this command existed, stop serving, move `.chroma/` to a backup location, and run ingestion again.

To regenerate the README diagram, run `uv run python -m agents.rag.graph`.

## Production integration

The graph currently runs as a Python process. If the main application is written in Node.js, keep the Node server as the public application backend and expose this graph through a small Python API service, usually FastAPI:

```text
Frontend → Node.js API → FastAPI → LangGraph
```

Node.js can handle authentication, users, billing, and product-specific business logic. The Python service can handle the graph, model calls, retrieval, and answer validation.

The graph can also be deployed through a managed LangGraph/LangSmith deployment instead of hosting FastAPI yourself. The important boundary is the same: the Node application calls the graph through an API.

Before treating this repository as a production service, add:

- an HTTP API and request validation
- authentication between the Node and Python services
- rate limiting and timeouts
- persistent vector storage
- a checkpointer if conversations must resume across requests
- structured logging and tracing
- retry policies for transient provider failures
- tests that do not depend entirely on live model responses
- explicit document ingestion and versioning

## Design notes and current limitations

This repository favors visibility over abstraction. The graph stages are intentionally separate so that each decision can be inspected and tested. That also means the code makes several external model calls for one user question and is not optimized for minimum latency or cost.

The current implementation is a learning-oriented reference application. It is not a complete multi-tenant API, and it does not yet provide authentication, durable conversation memory, background jobs, or production-grade persistence.

## Upstream credit

Karrar al-zawaidy adapted this project from LangChain course materials by Eden Marco (`emarco177`). This version reorganizes the RAG workflow, separates indexing from serving, and bounds generation retries. The upstream Apache 2.0 license is included in [LICENSE](LICENSE).
