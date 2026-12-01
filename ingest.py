"""Build the document index used by the RAG agent."""

from hashlib import sha256

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from agents.rag.retrieve_documents_the_second_step.retriever import vector_store

SOURCE_URLS = [
    "https://www.harrypotter.com/discover/films/harry-potter-and-the-philosophers-stone",
    "https://www.harrypotter.com/discover/films/harry-potter-and-the-chamber-of-secrets",
    "https://www.harrypotter.com/discover/films/harry-potter-and-the-prisoner-of-azkaban",
]


def ingest() -> None:
    documents = WebBaseLoader(web_paths=SOURCE_URLS, raise_for_status=True).load()
    if len(documents) != len(SOURCE_URLS) or any(
        not document.page_content.strip() for document in documents
    ):
        raise RuntimeError("Could not load all film pages for indexing.")

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=300, chunk_overlap=60
    )
    chunks = {}
    for chunk in splitter.split_documents(documents):
        key = f"{chunk.metadata['source']}\n{chunk.page_content}"
        chunks[sha256(key.encode()).hexdigest()] = chunk

    vector_store.add_documents(list(chunks.values()), ids=list(chunks))
    print(f"Indexed {len(chunks)} chunks from {len(documents)} film pages.")


if __name__ == "__main__":
    ingest()
