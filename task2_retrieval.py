from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim
import torch

corpus = [
    "Python is a high-level programming language known for its readability",
    "Machine learning models require large amounts of training data",
    "The cat sleeps on the warm windowsill every afternoon",
    "Neural networks are inspired by biological brain structures",
    "My favorite pet is a small orange kitten named Mango",
    "Deep learning is a subset of machine learning using neural networks",
    "The stock market experienced significant volatility last quarter",
    "Transformers revolutionized natural language processing in 2017",
]

model = SentenceTransformer('all-MiniLM-L6-v2')

def retrieve(query: str, corpus_embeddings: torch.Tensor, top_k: int = 3) -> list[str]:
    query_embeddings = model.encode(
        query,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    scores = cos_sim(query_embeddings, corpus_embeddings)[0]

    top_k_results = torch.topk(scores, k=top_k)

    return [corpus[i] for i in top_k_results.indices]

queries = [
    "What is deep learning?",
    "Tell me about cats",
    "How do neural networks work?",
]

embeddings = model.encode(
    corpus,
    convert_to_tensor=True,
    normalize_embeddings=True
)

for q in queries:
    print(f"Query: {q}")
    results = retrieve(q, embeddings, top_k=3)
    for i, r in enumerate(results):
        print(f"  {i+1}. {r}")
    print()