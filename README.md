# ChainMind Lab: When to Use Which RAG Strategy

Welcome to the **ChainMind Lab** repository! This package provides a modular implementation of various Retrieval-Augmented Generation (RAG) strategies, a RAGAS-like evaluation harness, and a stateful LangGraph-based conversational agent.

## Executive Summary

We developed and benchmarked multiple RAG paradigms on a targeted dataset. The goal was to quantitatively measure Faithfulness, Answer Relevance, and Context Recall to establish best practices.

### Installation

```bash
# Clone the repository
git clone https://github.com/Usman-Amin-AI/ChainMind-Lab.git
cd chainmind-lab

# Install in editable mode
pip install -e .
```

See the `examples/` directory for Jupyter Notebooks demonstrating how to use the RAG APIs, the Evaluation Harness, and the Conversational Agent.

---

## Benchmark Results

### Phase 2: RAG Strategy Comparison
We tested four main paradigms:
- **Basic RAG**: Standard dense retrieval followed by an LLM prompt.
- **RAG-Token**: The model marginalizes over retrieved documents at the token level during generation.
- **RAG-Sequence**: The model marginalizes over documents at the sequence level.
- **RAFT**: Retrieval-Augmented Fine-Tuning paradigm (prompting with context and reasoning).

| Variant | Answer Relevance | Faithfulness | Context Recall | Composite RAGAS Score |
| --- | --- | --- | --- | --- |
| **Basic RAG (Flan-T5)** | **0.861** | **0.895** | **0.283** | **0.650** |
| **RAFT (Zero-shot)** | 0.394 | 0.485 | 0.150 | 0.351 |
| **RAG-Sequence** | 0.040 | 0.488 | 0.050 | 0.312 |
| **RAG-Token** | 0.594 | 0.000 | 0.050 | 0.020 |

**Conclusion**: Basic RAG heavily outperformed the other implementations out-of-the-box. Token/Sequence-level RAG models severely hallucinated without extensive fine-tuning. RAFT showed promise but had high variance.

### Phase 4: Vector Store & Embedding Comparison
We substituted FAISS, Chroma, and Qdrant, alongside `mpnet-base` and `bge-small` embeddings. 
**Finding**: Because our experimental knowledge base was small, **every combination retrieved identical top-K documents, resulting in perfectly identical evaluation scores**.

---

## When to Use Which RAG Strategy: Recommendations

Based on our empirical testing, here are the recommendations for deployment:

### 1. Low-Latency Chat / Internal Knowledge Bases
**Recommendation**: Use **Basic RAG** with **FAISS** (in-memory) or **Chroma**.
- **Why**: Basic RAG proved to be highly faithful and relevant without the overhead of sequence marginalization. It is computationally lightweight. If your corpus fits in memory, FAISS offers lightning-fast vector search.

### 2. High-Accuracy Research Q&A
**Recommendation**: Use **Basic RAG** coupled with **Qdrant**, or explore **RAFT** if you have fine-tuning capacity.
- **Why**: For massive datasets, you need a scalable vector database like Qdrant. If you want the model to implicitly learn *how* to extract information rather than just concatenating it, RAFT is structurally superior—but it *requires* explicit fine-tuning on your domain data to surpass Basic RAG.

### 3. Production Enterprise Search
**Recommendation**: Don't over-engineer embeddings for small corpora.
- **Why**: Our tests proved that highly complex embedding models (like `mpnet-base`) yield identical results to smaller models (`bge-small`) on non-ambiguous or tiny datasets. Only scale up your embedding dimensionality when your dataset introduces significant semantic ambiguity.

---
*Built with LangChain, LangGraph, and HuggingFace.*
