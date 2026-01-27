sample_text = """Artificial intelligence has transformed how we interact with technology. Machine learning, a subset of AI, enables computers to learn from data without explicit programming.

Deep learning takes this further by using neural networks with many layers. These networks can recognize patterns in images, text, and speech with remarkable accuracy.

The transformer architecture, introduced in 2017, revolutionized natural language processing. Models like GPT and BERT use transformers to understand and generate human-like text.

Retrieval-augmented generation combines the power of large language models with external knowledge bases. This approach helps reduce hallucinations and provides more accurate, up-to-date information."""

def chunk_by_chars(text: str, chunk_size: int = 200, overlap: int = 50) -> list[str]:
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
    
    return chunks

def chunk_by_sentences(text: str, sentences_per_chunk: int = 2) -> list[str]:
    sentences = text.replace("\n", " ").split(". ")
    
    chunks = []
    for i in range(0, len(sentences), sentences_per_chunk):
        chunk = ". ".join(sentences[i:i + sentences_per_chunk])
        if not chunk.endswith("."):
            chunk += "."
        chunks.append(chunk)
    return chunks

def chunk_by_paragraphs(text: str) -> list[str]:
    chunks = text.split("\n\n")
    chunks = [c.strip() for c in chunks if c.strip()]
    return chunks

print(chunk_by_chars(sample_text, chunk_size=150, overlap=30))
print(chunk_by_sentences(sample_text, sentences_per_chunk=2))
print(chunk_by_paragraphs(sample_text))
