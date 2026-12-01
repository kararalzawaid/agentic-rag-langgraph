from dotenv import load_dotenv

load_dotenv()

from agents.rag.graph import app

if __name__ == "__main__":
    print("Hello Advanced RAG")
    print(app.invoke(input={"question": "Who directed the first Harry Potter film?"}))
