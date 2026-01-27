import os
import chromadb
from dotenv import load_dotenv
from google import genai

load_dotenv()

document = """
    Python is a high-level, general-purpose programming language. Its design philosophy emphasizes code readability with the use of significant indentation. Python is dynamically typed and garbage-collected. It supports multiple programming paradigms, including structured, object-oriented, and functional programming.

    Python was conceived in the late 1980s by Guido van Rossum at Centrum Wiskunde & Informatica (CWI) in the Netherlands. The first version was released in 1991. Guido van Rossum was the lead developer until July 2018, when he announced his permanent vacation from his responsibilities as Python's chief architect.

    Python consistently ranks as one of the most popular programming languages. It is used for web development, data science, artificial intelligence, scientific computing, and automation. Major companies using Python include Google, Facebook, Netflix, and Spotify.

    Python's standard library is extensive, offering modules for file I/O, system calls, sockets, and interfaces to graphical user interface toolkits. Third-party packages are managed through pip and the Python Package Index (PyPI), which hosts over 400,000 packages.

    Python 2.0 was released in 2000, introducing list comprehensions and garbage collection. Python 3.0, released in 2008, was a major revision that is not completely backward-compatible with Python 2. Python 2 reached end-of-life in January 2020.
"""

# === STEP 1: CHUNKING ===
def chunk_document(text: str) -> list[str]:
    chunks = text.split("\n\n")
    chunks = [c.strip() for c in chunks if c.strip()]
    return chunks

# === STEP 2: CREATE VECTOR STORE ===
def create_vector_store(chunks: list[str]) -> chromadb.Collection:
    client = chromadb.Client()
    collection = client.create_collection(name="python_docs")

    for i, chunk in enumerate(chunks):
        collection.add(
            documents=[chunk],
            metadatas=[{"source": f"doc_{i}"}],
            ids=[f"chunk_{i}"]
        )
    
    return collection

# === STEP 3: RETRIEVE ===
def retrieve_relevant_chunks(collection: chromadb.Collection, query: str, top_k: int = 3) -> list[str]:
    results = collection.query(
        query_texts=[query],
        n_results=top_k
    )
    
    return results['documents'][0]

# === STEP 4: GENERATE ANSWER ===
def generate_answer(retrieved_chunks: list[str], query: str) -> str:
    context = "\n\n".join(retrieved_chunks)
    prompt = f"""Answer the question based ONLY on the context provided below.
                If the context does not contain enough information to answer, respond with: "I don't have information about this in my knowledge base."

                Context:
                {context}

                Question: {query}

                Answer:
    """

    
    client = genai.Client()
    
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    
    return response.text

# === STEP 5: RAG PIPELINE ===
def rag(query:str, collection:chromadb.Collection) -> str:
    chunks = retrieve_relevant_chunks(collection, query)
    answer = generate_answer(chunks, query)
    return answer

chunks = chunk_document(document)
print(f"Created {len(chunks)} chunks.")

collection = create_vector_store(chunks)
print("Vector store created.")

# test_queries = [
#     "Who created Python?",
#     "What companies use Python?",
#     "When did Python 2 reach end of life?",
# ]

# for query in test_queries:
#     print(f"\nQuery: {query}")
#     answer = rag(query, collection)
#     print(f"Answer: {answer}")

query = "What is Javascript?"
answer = rag(query, collection)
print(f"\nQuery: {query}")
print(f"Answer: {answer}")