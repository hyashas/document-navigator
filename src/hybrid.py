import re
import numpy as np
from rank_bm25 import BM25Okapi
from index import embed_texts

RRF_K = 60          # standard constant for Reciprocal Rank Fusion
_bm25_cache = {}


def tokenize(text):
    """Lowercase words and numbers, e.g. 'Cash on Delivery' -> ['cash', 'on', 'delivery']."""
    return re.findall(r"[a-z0-9]+", text.lower())


def get_bm25(chunks):
    """Build the BM25 keyword index once per set of chunks."""
    key = (len(chunks), chunks[0]["text"], chunks[-1]["text"])
    if key not in _bm25_cache:
        _bm25_cache[key] = BM25Okapi([tokenize(c["text"]) for c in chunks])
    return _bm25_cache[key]


def hybrid_retrieve(query, index, chunks, k=5):
    """Combine vector search (meaning) and BM25 (keywords) with Reciprocal Rank Fusion."""
    n = len(chunks)

    # 1. Vector search: rank every chunk by cosine similarity
    vec_scores, vec_ids = index.search(embed_texts([query]), n)
    cosine = dict(zip(vec_ids[0].tolist(), vec_scores[0].tolist()))
    vec_rank = {idx: r for r, idx in enumerate(vec_ids[0].tolist(), start=1)}

    # 2. BM25 keyword search: rank every chunk by keyword overlap
    bm25_scores = get_bm25(chunks).get_scores(tokenize(query))
    bm25_rank = {int(idx): r for r, idx in enumerate(np.argsort(-bm25_scores), start=1)}

    # 3. Reciprocal Rank Fusion: chunks ranked high by either method move up
    fused = {i: 1 / (RRF_K + vec_rank[i]) + 1 / (RRF_K + bm25_rank[i]) for i in range(n)}
    top = sorted(fused, key=fused.get, reverse=True)[:k]

    results = []
    for rank, i in enumerate(top, start=1):
        c = chunks[i]
        results.append({
            "rank": rank,
            "chunk_id": c["chunk_id"],
            "file": c["file"],
            "page": c["page"],
            "score": round(float(cosine[i]), 3),       # cosine similarity (used for confidence)
            "bm25": round(float(bm25_scores[i]), 2),   # keyword score
            "fused": round(fused[i], 4),               # final hybrid score used for ranking
            "text": c["text"],
        })
    return results


if __name__ == "__main__":
    from index import load_index
    index, chunks = load_index()
    question = "When is Cash on Delivery available?"
    print("Question:", question, "\n")
    for r in hybrid_retrieve(question, index, chunks, k=5):
        print(f"#{r['rank']}  cosine={r['score']}  bm25={r['bm25']}  fused={r['fused']}  {r['chunk_id']}")
