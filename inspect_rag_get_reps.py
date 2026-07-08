import transformers

# Get the source code of the private method
print(inspect.getsource(transformers.models.rag.retriever.RagRetriever._get_question_reps))
