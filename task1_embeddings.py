from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

model = SentenceTransformer('all-MiniLM-L6-v2')

sentences = [
    "The cat sat  on the mat",
    "A kitten rested on the rug",
    "The stock market crashed yesterday",
    "I love programming in Python",
    "Python is my favorite programming language",
]

embeddings = model.encode(
    sentences,
    convert_to_tensor = True,
    normalize_embeddings = True
)

score = cos_sim(embeddings, embeddings)

print(score)