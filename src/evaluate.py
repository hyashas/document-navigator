import re
import faiss
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ingest import load_pdfs, make_chunks
from index import embed_texts, retrieve, load_index
from answer import answer_question

EVAL_FILE = "eval/eval_set.csv"
CONFIGS = [(150, 30), (300, 50), (600, 100)]   # (chunk_size, overlap) to compare
MAIN_CONFIG = (150, 30)                          # the one the app uses
KS = [3, 5]


def build_memory_index(chunk_size, overlap):
    """Build a FAISS index in memory (not saved) for one chunking setting."""
    chunks = make_chunks(load_pdfs(), chunk_size, overlap)
    vectors = embed_texts([c["text"] for c in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index, chunks


def score_retrieval(results, gold_file, k):
    top = results[:k]
    relevant = sum(1 for r in top if r["file"] == gold_file)
    return {
        f"precision@{k}": relevant / k,                  # share of top-k from the right file
        f"hit@{k}": 1 if relevant > 0 else 0,            # did the right file appear at all?
    }


def normalize(text):
    text = text.lower().replace("–", "-").replace("—", "-")
    return re.sub(r"[^a-z0-9\- ]", " ", text)


def key_phrase_match(answer, key_phrase):
    """Lightweight answer check: most words of the gold key phrase appear in the answer."""
    words = normalize(key_phrase).split()
    found = sum(1 for w in words if w in normalize(answer).split())
    return found / len(words) >= 0.8


def evaluate_retrieval(eval_df):
    rows = []
    for chunk_size, overlap in CONFIGS:
        index, chunks = build_memory_index(chunk_size, overlap)
        for _, q in eval_df.iterrows():
            gold_file = q["gold_citation"].split(":")[0]
            results = retrieve(q["question"], index, chunks, k=max(KS))
            row = {"config": f"{chunk_size}/{overlap}", "chunks": len(chunks), "id": q["id"],
                   "question": q["question"], "gold": q["gold_citation"],
                   "top3": ", ".join(r["chunk_id"] for r in results[:3]),
                   "top1_score": results[0]["score"]}
            for k in KS:
                row.update(score_retrieval(results, gold_file, k))
            rows.append(row)
    return pd.DataFrame(rows)


def evaluate_answers(eval_df):
    index, chunks = load_index()
    rows = []
    for _, q in eval_df.iterrows():
        result = answer_question(q["question"], index, chunks)
        rows.append({
            "id": q["id"],
            "question": q["question"],
            "gold": q["gold_citation"],
            "answer": result["answer"],
            "citations": ", ".join(result["citations"]),
            "citation_correct": q["gold_citation"] in result["citations"],
            "key_phrase_match": key_phrase_match(result["answer"], q["gold_key_phrase"]),
            "refused": result["refused"],
        })
    return pd.DataFrame(rows)


def save_plot(summary):
    ax = summary[[f"precision@{k}" for k in KS] + [f"hit@{k}" for k in KS]].plot.bar(rot=0, figsize=(8, 4))
    ax.set_title("Retrieval quality by chunking setting (chunk size / overlap)")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("chunk size / overlap (characters)")
    plt.tight_layout()
    plt.savefig("eval/precision_at_k.png", dpi=150)


def write_report(retrieval_df, summary, answers_df):
    main = f"{MAIN_CONFIG[0]}/{MAIN_CONFIG[1]}"
    main_df = retrieval_df[retrieval_df["config"] == main]
    good = main_df.sort_values(["precision@3", "top1_score"], ascending=False).head(4)
    bad = main_df.sort_values(["precision@3", "top1_score"]).head(4)
    answers = answers_df.set_index("id")

    def example(row):
        a = answers.loc[row["id"]]
        return (f"- **{row['id']}: {row['question']}**\n"
                f"  - Gold: `{row['gold']}`\n"
                f"  - Retrieved (top 3): {row['top3']}\n"
                f"  - precision@3 = {row['precision@3']:.2f}, top-1 score = {row['top1_score']}\n"
                f"  - Answer: {a['answer']}\n")

    lines = [
        "# Retrieval Evaluation Report - Document Navigator\n",
        "## Setup",
        "- PDFs: 10 (synthetic sample data pack, 1 page each)",
        f"- Chunking compared (characters): {', '.join(f'{c}/{o}' for c, o in CONFIGS)} (size/overlap)",
        f"- Setting used by the app: {main}",
        "- Embeddings model: OpenAI text-embedding-3-small (cosine similarity)",
        "- Vector index: FAISS IndexFlatIP on L2-normalised vectors",
        f"- Evaluation set: {len(answers_df)} questions with gold citations (eval/eval_set.csv)\n",
        "## Metrics",
        "- **precision@k**: share of the top-k retrieved chunks that come from the gold file.",
        "- **hit@k** (recall@k in the data pack): 1 if any of the top-k chunks comes from the gold file.\n",
        summary.round(3).to_markdown(),
        "\n![precision@k](eval/precision_at_k.png)\n",
        "Note: each PDF is only one short page, so it produces just a few chunks. With 300-character chunks a file "
        "has 2 chunks, so precision@5 can be at most 0.4 even when retrieval is perfect. hit@k is the fairer "
        "measure of whether the right document was found; precision@k shows how much noise comes with it.\n",
        "## Answer checks (setting used by the app)",
        f"- Citation correct (gold citation among the answer's citations): "
        f"{answers_df['citation_correct'].sum()}/{len(answers_df)}",
        f"- Key-phrase match (>= 80% of the gold key phrase's words in the answer): "
        f"{answers_df['key_phrase_match'].sum()}/{len(answers_df)}",
        f"- Refused: {answers_df['refused'].sum()}/{len(answers_df)}\n",
        "## Examples (Good)",
        *[example(r) for _, r in good.iterrows()],
        "## Examples (Failures / weakest)",
        *[example(r) for _, r in bad.iterrows()],
        "## What changed to improve retrieval",
        "- _Fill in after reading the numbers above: which chunk size worked best and why, what you tried "
        "(chunk size, overlap, top-k, refusal threshold), and what you would try next (e.g. hybrid BM25 + vector "
        "search, a reranker)._\n",
    ]
    with open("retrieval_report.md", "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    eval_df = pd.read_csv(EVAL_FILE)

    print("Evaluating retrieval for each chunking setting...")
    retrieval_df = evaluate_retrieval(eval_df)
    summary = retrieval_df.groupby("config")[[f"precision@{k}" for k in KS] + [f"hit@{k}" for k in KS]].mean()
    summary = summary.loc[[f"{c}/{o}" for c, o in CONFIGS]]
    print(summary.round(3), "\n")

    print("Checking answers with the app's setting...")
    answers_df = evaluate_answers(eval_df)
    print(answers_df[["id", "citation_correct", "key_phrase_match", "refused"]], "\n")

    retrieval_df.to_csv("eval/retrieval_results.csv", index=False)
    answers_df.to_csv("eval/answer_results.csv", index=False)
    save_plot(summary)
    write_report(retrieval_df, summary, answers_df)
    print("Saved: eval/retrieval_results.csv, eval/answer_results.csv, eval/precision_at_k.png, retrieval_report.md")