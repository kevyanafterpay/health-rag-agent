import os
import time
import datetime
import requests
import xml.etree.ElementTree as ET
import chromadb
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


def get_medlineplus_url():
    """Try today and recent dates to find the latest available MedlinePlus XML."""
    today = datetime.date.today()
    for delta in range(7):
        date = today - datetime.timedelta(days=delta)
        url = f"https://medlineplus.gov/xml/mplus_topics_{date}.xml"
        try:
            r = requests.head(url, timeout=10)
            if r.status_code == 200:
                return url
        except Exception:
            continue
    raise RuntimeError("Could not find a valid MedlinePlus XML URL in the last 7 days.")
COLLECTION_NAME = "health_topics"
EMBED_MODEL = "text-embedding-3-small"

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
chroma_client = chromadb.PersistentClient(path="./chroma_db")


def fetch_topics():
    """Fetch MedlinePlus XML and return list of (id, title, summary) tuples."""
    url = get_medlineplus_url()
    print(f"Fetching MedlinePlus health topics from {url}...")
    response = requests.get(url, timeout=60)
    response.raise_for_status()

    root = ET.fromstring(response.content)
    topics = []

    for topic in root.findall(".//health-topic"):
        title = topic.get("title", "")
        topic_id = topic.get("id", "")
        # Get the full-summary element text
        summary_el = topic.find("full-summary")
        summary = summary_el.text.strip() if summary_el is not None and summary_el.text else ""
        if summary:
            topics.append((topic_id, title, summary))

    print(f"Found {len(topics)} topics with summaries.")
    return topics


def chunk_text(text, max_chars=1000):
    """Split text into chunks of ~max_chars characters, splitting on sentences."""
    sentences = text.replace("\n", " ").split(". ")
    chunks = []
    current = ""
    for sentence in sentences:
        if len(current) + len(sentence) < max_chars:
            current += sentence + ". "
        else:
            if current:
                chunks.append(current.strip())
            current = sentence + ". "
    if current:
        chunks.append(current.strip())
    return chunks


def embed_texts(texts, retries=5):
    """Embed a list of strings using OpenAI embeddings, with retry on rate limit."""
    for attempt in range(retries):
        try:
            response = client.embeddings.create(input=texts, model=EMBED_MODEL)
            return [item.embedding for item in response.data]
        except Exception as e:
            if "rate_limit" in str(e).lower() or "429" in str(e):
                wait = 2 ** attempt * 5  # 5s, 10s, 20s, 40s, 80s
                print(f"  Rate limit hit, waiting {wait}s...")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Exceeded retry limit for embeddings.")


def ingest():
    """Main ingestion pipeline."""
    # Delete and recreate collection for a fresh ingest
    try:
        chroma_client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = chroma_client.create_collection(COLLECTION_NAME)

    topics = fetch_topics()

    all_docs = []
    all_ids = []
    all_metadata = []

    for topic_id, title, summary in topics:
        chunks = chunk_text(summary)
        for i, chunk in enumerate(chunks):
            all_docs.append(chunk)
            all_ids.append(f"{topic_id}_chunk_{i}")
            all_metadata.append({"title": title, "topic_id": topic_id})

    print(f"Total chunks to embed: {len(all_docs)}")

    # Embed in batches of 100 (OpenAI rate limit friendly)
    batch_size = 100
    for i in range(0, len(all_docs), batch_size):
        batch_docs = all_docs[i:i + batch_size]
        batch_ids = all_ids[i:i + batch_size]
        batch_meta = all_metadata[i:i + batch_size]
        embeddings = embed_texts(batch_docs)
        collection.add(
            documents=batch_docs,
            embeddings=embeddings,
            ids=batch_ids,
            metadatas=batch_meta,
        )
        print(f"  Embedded {min(i + batch_size, len(all_docs))}/{len(all_docs)} chunks")
        time.sleep(1)  # Stay under 1M TPM rate limit

    print("Ingestion complete. Data stored in ./chroma_db")


if __name__ == "__main__":
    ingest()
