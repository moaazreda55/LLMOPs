import os 
from utils.model_loader import ModelLoader
from src.retriever import ConverstionalRag
from langsmith import Client
from langsmith.evaluation import evaluate
from langchain_google_genai import GoogleGenerativeAI


model = ModelLoader()
embedding = model.load_embedding()

def rag_answer(inputs: dict) -> dict:
    question = inputs.get("question","")
    session_id = inputs.get("session_id", "")
    index_path = f"faiss_index/{session_id}"
    rag = ConverstionalRag()
    rag.load_retriever(index_path,embedding)
    rag.build_chain()
    answer = rag.ask(question)

    return {"answer": answer}


def correctness(run,example):

    actual = run.outputs.get("answer","")
    expected = example.outputs.get("answer","")

    llm = GoogleGenerativeAI(
        model="gemini-2.5-pro",
        temperature=0
    )
    
    prompt = f"""
    compare these answers:
    Question: {example.outputs.get("question")}

    expected: {expected}
    actual: {actual}

    Are they semantically the same?
    Answer only : correct or incorrect """

    result = llm.invoke(prompt).content
    score = 1 if "correct" in result.lower() else 0

    return {"score": score}

def main():

    evaluate(
        rag_answer,
        data="my_data",
        evaluators=[correctness],
        experiment_prefix="simple-rag-test"
    )

if __name__ == "__main__":
    main()