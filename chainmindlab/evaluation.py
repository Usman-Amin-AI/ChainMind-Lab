import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sentence_transformers import SentenceTransformer
from transformers import pipeline

class RAGAEvaluator:
    """A RAGAS-like evaluation harness computing relevance, faithfulness, and context recall."""
    def __init__(self):
        self.nli = pipeline('text-classification', model='facebook/bart-large-mnli', device=-1, return_all_scores=True)
        self.st_small = SentenceTransformer('all-MiniLM-L6-v2')
        
    def evaluate(self, question: str, generated_answer: str, retrieved_passages: list[str], reference_answer: str = "") -> dict:
        # Relevance
        if reference_answer:
            gen_emb = self.st_small.encode(generated_answer, convert_to_numpy=True)
            ref_emb = self.st_small.encode(reference_answer, convert_to_numpy=True)
            relevance = float(np.dot(gen_emb, ref_emb) / (np.linalg.norm(gen_emb) * np.linalg.norm(ref_emb) + 1e-12))
        else:
            relevance = 0.0
            
        # Faithfulness (NLI)
        entail_scores = []
        for p in retrieved_passages:
            try:
                scores = self.nli(p, generated_answer)
            except:
                scores = self.nli(p + "\n\n" + generated_answer)
            
            score_val = 0.0
            if isinstance(scores, list):
                entries = scores[0] if len(scores) > 0 and isinstance(scores[0], list) else scores
                for entry in entries:
                    lbl = entry.get('label', '').upper()
                    if 'ENTAIL' in lbl or 'SUPPORT' in lbl:
                        score_val = max(score_val, entry.get('score', 0.0))
            entail_scores.append(score_val)
        faithfulness = max(entail_scores) if entail_scores else 0.0
        
        # Recall
        gen_tokens = set(generated_answer.lower().split())
        retrieved_text = '\n'.join(retrieved_passages)
        retrieved_tokens = set(retrieved_text.lower().split())
        overlap = gen_tokens & retrieved_tokens
        recall = len(overlap) / max(1, len(retrieved_tokens))
        
        # Composite
        ragas_score = 0.6 * faithfulness + 0.4 * recall
        
        return {
            "relevance": relevance,
            "faithfulness": faithfulness,
            "recall": recall,
            "ragas_score": ragas_score
        }
