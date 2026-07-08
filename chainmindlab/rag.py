from typing import List, Dict
import warnings
warnings.filterwarnings('ignore')

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from langchain_community.vectorstores import FAISS, Chroma
from langchain_qdrant import QdrantVectorStore
from langchain_core.embeddings import Embeddings

class SimpleRAG:
    """A minimal RAG class using Flan-T5 for generation and a pluggable LangChain vector store."""
    def __init__(self, vectorstore_type: str, embeddings: Embeddings, passages: List[str]):
        self.vectorstore_type = vectorstore_type.lower()
        self.tokenizer = AutoTokenizer.from_pretrained('google/flan-t5-small')
        self.model = AutoModelForSeq2SeqLM.from_pretrained('google/flan-t5-small')
        
        if self.vectorstore_type == "faiss":
            self.vectorstore = FAISS.from_texts(passages, embeddings)
        elif self.vectorstore_type == "chroma":
            self.vectorstore = Chroma.from_texts(passages, embeddings)
        elif self.vectorstore_type == "qdrant":
            self.vectorstore = QdrantVectorStore.from_texts(
                passages, embeddings, location=":memory:", collection_name="chainmind_qdrant"
            )
        else:
            raise ValueError(f"Unknown vectorstore type: {vectorstore_type}")

    def query(self, q: str, top_k: int = 3) -> Dict[str, str]:
        docs = self.vectorstore.similarity_search(q, k=top_k)
        retrieved_passages = [d.page_content for d in docs]
        
        context = '\n\n'.join(retrieved_passages)
        prompt = f"Answer the question using the context below:\n\n{context}\n\nQuestion: {q}\nAnswer:"
        
        inputs = self.tokenizer(prompt, return_tensors='pt')
        out = self.model.generate(**{k: v for k, v in inputs.items()})
        gen_text = self.tokenizer.batch_decode(out, skip_special_tokens=True)[0]
        
        return {
            "answer": gen_text,
            "retrieved_passages": retrieved_passages
        }
