import chromadb

client = chromadb.Client()

collection = client.create_collection(name="my_docs")

collection.add(
    documents=["doc1 text", "doc2 text"],
    ids=["id1", "id2"]
)

results = collection.query(
    query_texts=["my question from doc1"],
    n_results=1
)

print(results["documents"])