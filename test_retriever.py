from retriever import ArabicRetriever

retriever = ArabicRetriever(
    "arabic_rag_subset.csv",
    "arabic_rag.index"
)

question = "متى انسحب العثمانيون من سوريا؟"

print("Question:", question)

results = retriever.search(question, top_k=3)

for i, passage in enumerate(results, start=1):
    print("\nResult:", i)
    print("Document ID:", passage["doc_id"])
    print("Similarity Score:", passage["score"])
    print("Passage:", passage["text"][:500])
    print("-" * 50)