import os
import sys

# Ensure chainmindlab can be imported
try:
    from chainmindlab import SimpleRAG, RAGAEvaluator
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError as e:
    print(f"Failed to import package: {e}")
    sys.exit(1)

def test_rag_and_evaluation():
    print("Testing local RAG initialization...")
    passages = ["This is a test passage.", "RAG pipelines combine retrieval and generation."]
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    rag = SimpleRAG(vectorstore_type="faiss", embeddings=embeddings, passages=passages)
    
    print("Testing query generation...")
    response = rag.query("What do RAG pipelines combine?")
    assert "answer" in response
    assert "retrieved_passages" in response
    print(f"Generated Answer: {response['answer']}")
    
    print("Testing RAGAEvaluator...")
    evaluator = RAGAEvaluator()
    score = evaluator.evaluate(
        question="What do RAG pipelines combine?",
        generated_answer=response["answer"],
        retrieved_passages=response["retrieved_passages"],
        reference_answer="RAG pipelines combine retrieval and generation."
    )
    
    assert "ragas_score" in score
    assert score["ragas_score"] >= 0.0
    print(f"Evaluated Score: {score}")
    
    print("All tests passed successfully!")

if __name__ == "__main__":
    test_rag_and_evaluation()
