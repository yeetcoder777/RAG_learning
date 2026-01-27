import requests
from bs4 import BeautifulSoup
import chromadb
from google import genai
from dotenv import load_dotenv
import re

load_dotenv()

def scrape_transcript(season: int, episode: int) -> dict:
    url = f"https://bigbangtrans.wordpress.com/series-{season}-episode-{episode}"
    
    response = requests.get(url)
    if response.status_code != 200:
        print(f"Failed to fetch")
        return None
    
    soup = BeautifulSoup(response.content, 'html.parser')
    
    title_tag = soup.find('h2', class_='title')
    title = title_tag.get_text(strip=True) if title_tag else f"S{season}E{episode}"
    
    content_div = soup.find('div', class_='entrytext')
    if not content_div:
        print("Transcript content not found.")
        return None
    
    paragraphs = content_div.find_all('p')
    
    lines = []
    
    for p in paragraphs:
        text = p.get_text(strip=True)
        if text:
            lines.append(text)
        
        
    transcript = '\n'.join(lines)
    output = {
        "text": transcript,
        "metadata": {
            "source": url,
            "title": title,
            "season": season,
            "episode": episode
        }
    }
    
    print(output)
    
    return output

    
# print(scrape_transcript(10,20))

def chunk_by_scenes(transcript: str, metadata: dict) -> list:
    scenes = re.split(r'(Scene:[^.]+\.)', transcript)
    
    chunks = []
    current_scene = "Opening"
    current_lines = []
    
    for scene in scenes:
        scene = scene.strip()
        
        if not scene:
            continue
        
        if scene.startswith("Scene:"):
            if current_lines:
                chunks.append({
                    "text": '\n'.join(current_lines),
                    "metadata": {
                        **metadata,
                        "scene": current_scene,
                        "chunk_size": len(current_lines[0])
                    }
                })
                
            current_scene = scene
            current_lines = []
        else:
            current_lines.append(scene)
            
    if current_lines:
        chunks.append({
            "text": '\n'.join(current_lines),
            "metadata": {
                **metadata,
                "scene": current_scene,
                "chunk_size": len(chunks)
            }
        })

    print(chunks)

    return chunks

# print(chunk_by_scenes(scrape_transcript(1,1)['text'], scrape_transcript(1,1)['metadata']))

def create_vector_store(chunks: list):
    client = chromadb.Client()
    collection = client.create_collection(name="big_bang_transcripts")
    
    for i, chunk in enumerate(chunks):
        collection.add(
            documents=[chunk['text']],
            metadatas=[chunk['metadata']],
            ids=[f"chunk_{i}"]
        )
        
    print(collection)
    
    return collection

# print(create_vector_store(chunk_by_scenes(scrape_transcript(1,1)['text'], scrape_transcript(1,1)['metadata'])))

def retrieve_chunks(collection: chromadb.Collection, query: str, n: int = 3):
    results = collection.query(
        query_texts = [query],
        n_results = n,
        include = ["documents", "metadatas"]
    )
    
    return results['documents'][0], results['metadatas'][0]

def generate_answer(query: str, retrieved_chunks: list):
    context = "\n\n".join(retrieved_chunks)
    
    prompt = f"""Answer the question based ONLY on the provided TV transcript context.
If the context doesn't contain the answer, say "I don't have information about this."

Context:
{context}

Question: {query}

Answer:"""
    
    client = genai.Client()
    
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    
    return response.text

def rag(query: str, collection: chromadb.Collection):
    chunks, metadatas = retrieve_chunks(collection=collection, query=query)
    answer = generate_answer(query=query, retrieved_chunks=chunks)
    
    sources = set()
    for metadata in metadatas:
        sources.add(f"{metadata['title']} (S{metadata['season']}E{metadata['episode']}) - {metadata['source']}")
        
    source_text = "\n".join(f"- {source}" for source in sources)
    
    return f"{answer}\n\nSources:\n{source_text}"

if __name__ == "__main__":
    all_chunks = []
    
    episodes = [
        (1, 1),
        (1, 2),
        (10, 23),
    ]
    
    for season, episode in episodes:
        print(f"Scraping S{season}E{episode}...")
        data = scrape_transcript(season, episode)
        
        if data:
            chunks = chunk_by_scenes(data["text"], data["metadata"])
            all_chunks.extend(chunks)
            print(f"  → {len(chunks)} scenes")
    
    print(f"\nTotal chunks: {len(all_chunks)}")
    
    collection = create_vector_store(all_chunks)
    print("Vector store ready!\n")
    
    while True:
        query = input("Ask about Big Bang Theory (or 'quit'): ")
        if query.lower() == 'quit':
            break
        
        answer = rag(query, collection)
        print(f"\n{answer}\n")

    