from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

load_dotenv()

CHROMA_PATH = str(Path(__file__).resolve().parents[3] / ".chroma")

vector_store = Chroma(
    collection_name="rag-chroma",
    persist_directory=CHROMA_PATH,
    embedding_function=OpenAIEmbeddings(),
)
retriever = vector_store.as_retriever()
