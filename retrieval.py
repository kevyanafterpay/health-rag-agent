import os
import chromadb
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

COLLECTION_NAME = "health_topics"
EMBED_MODEL = "text-embedding-3-small"
TOP_K = 4  # Number of chunks to retrieve

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_collection(COLLECTION_NAME)


def retrieve(query: str) -> list[dict]:
    """
    Embed the query and return top-k relevant chunks.
    Returns a list of dicts with 'text', 'title', 'topic_id'.
    """
    response = client.embeddings.create(input=[query], model=EMBED_MODEL)
    query_embedding = response.data[0].embedding

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=TOP_K,
        include=["documents", "metadatas"],
    )

    chunks = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        chunks.append({
            "text": doc,
            "title": meta.get("title", ""),
            "topic_id": meta.get("topic_id", ""),
        })

    return chunks


def format_context(chunks: list[dict]) -> str:
    """Format retrieved chunks into a single context string for the LLM."""
    parts = []
    for chunk in chunks:
        parts.append(f"[{chunk['title']}]\n{chunk['text']}")
    return "\n\n---\n\n".join(parts)
