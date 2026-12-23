import os
import json
import numpy as np
import faiss
from dotenv import load_dotenv
from openai import OpenAI
from ingest import load_pdfs, make_chunks

load_dotenv()                      # reads OPENAI_API_KEY from the .env file
client = OpenAI()

EMBED_MODEL = "text-embedding-3-small"
INDEX_DIR = "index"


def embed_texts(texts):
    response = client.embeddings.create(model=EMBED_MODEL, input=texts)
    vectors = np.array([item.embedding for item in response.data], dtype="float32")
    faiss.normalize_L2(vectors)    # so inner product = cosine similarity
    return vectors


def build_index(chunk_size=150, overlap=30):
    chunks = make_chunks(load_pdfs(), chunk_size, overlap)
    vectors = embed_texts([c["text"] for c in chunks])

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    os.makedirs(INDEX_DIR, exist_ok=True)
    faiss.write_index(index, f"{INDEX_DIR}/faiss.index")
    with open(f"{INDEX_DIR}/chunks.json", "w") as f:
        json.dump(chunks, f, indent=2)
    return index, chunks


def load_index():
    index = faiss.read_index(f"{INDEX_DIR}/faiss.index")
    with open(f"{INDEX_DIR}/chunks.json") as f:
        chunks = json.load(f)
    return index, chunks


def retrieve(query, index, chunks, k=5):
    query_vector = embed_texts([query])
    scores, ids = index.search(query_vector, k)

    results = []
    for rank, (score, idx) in enumerate(zip(scores[0], ids[0]), start=1):
        chunk = chunks[idx]
        results.append({
            "rank": rank,
            "chunk_id": chunk["chunk_id"],
            "file": chunk["file"],
            "page": chunk["page"],
            "score": round(float(score), 3),
            "text": chunk["text"],
        })
    return results


if __name__ == "__main__":
    index, chunks = build_index()
    print(f"Indexed {index.ntotal} chunks\n")

    question = "What is the return window for most products?"
    print("Question:", question, "\n")
    for r in retrieve(question, index, chunks, k=3):
        print(f"#{r['rank']}  score={r['score']}  {r['chunk_id']}")
        print("   ", r["text"][:120], "...\n")