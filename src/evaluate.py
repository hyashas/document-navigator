import re
import faiss
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ingest import load_pdfs, make_chunks
from index import embed_texts, retrieve, load_index
from hybrid import hybrid_retrieve
from answer import answer_question

EVAL_FILE = "eval/eval_set.csv"
CONFIGS = [(150, 30), (300, 50), (600, 100)]   # (chunk_size, overlap) to compare
MAIN_CONFIG = (150, 30)                          # the one the app uses
METHODS = ["vector", "hybrid"]                   # retrieval methods to compare
DEFAULT_METHOD = "vector"                        # the one the app uses by default
KS = [3, 5]
METRICS = [f"precision@{k}" for k in KS] + [f"hit@{k}" for k in KS]


def build_memory_index(chunk_size, overlap):
    """Build a FAISS index in memory (not saved) for one chunking setting."""
    chunks = make_chunks(load_pdfs(), chunk_size, overlap)
    vectors = embed_texts([c["text"] for c in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index, chunks


def run_retrieval(method, question, index, chunks, k):
    if method == "hybrid":
        return hybrid_retrieve(question, index, chunks, k)
    return retrieve(question, index, chunks, k)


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
        for method in METHODS:
            for _, q in eval_df.iterrows():
                gold_file = q["gold_citation"].split(":")[0]
                results = run_retrieval(method, q["question"], index, chunks, max(KS))
                row = {"method": method, "config": f"{chunk_size}/{overlap}", "chunks": len(chunks),
                       "id": q["id"], "question": q["question"], "gold": q["gold_citation"],
                       "top3": ", ".join(r["chunk_id"] for r in results[:3]),
                       "top1_score": results[0]["score"]}
                for k in KS:
                    row.update(score_retrieval(results, gold_file, k))
                rows.append(row)
    return pd.DataFrame(rows)


def evaluate_answers(eval_df):
    """Run the full pipeline (with the app's chunking) for each retrieval method."""
    index, chunks = load_index()
    rows = []
    for method in METHODS:
        for _, q in eval_df.iterrows():
            result = answer_question(q["question"], index, chunks, method=method)
            rows.append({
                "method": method,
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
    p3 = summary["precision@3"].unstack("method")[METHODS]
    p3 = p3.loc[[f"{c}/{o}" for c, o in CONFIGS]]
    ax = p3.plot.bar(rot=0, figsize=(8, 4), color=["#1D1B58", "#1F8FD0"])
    ax.set_title("precision@3: vector vs hybrid (BM25 + vector) retrieval")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("chunk size / overlap (characters)")
    ax.set_ylabel("precision@3")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=9)
    plt.tight_layout()
    plt.savefig("eval/precision_at_k.png", dpi=150)


def previous_what_changed():
    """Keep the hand-written 'What changed' section when the report is regenerated."""
    try:
        old = open("retrieval_report.md", encoding="utf-8", errors="replace").read()
        marker = "## What changed to improve retrieval"
        if marker in old:
            return old.split(marker, 1)[1].strip() + "\n"
    except FileNotFoundError:
        pass
    return "- _Fill in after reading the numbers above._\n"


def write_report(retrieval_df, summary, answers_df):
    main = f"{MAIN_CONFIG[0]}/{MAIN_CONFIG[1]}"
    answer_summary = answers_df.groupby("method")[["citation_correct", "key_phrase_match", "refused"]].sum()
    best_method = DEFAULT_METHOD                 # examples shown for the app's default retrieval
    main_df = retrieval_df[(retrieval_df["config"] == main) & (retrieval_df["method"] == best_method)]
    good = main_df.sort_values(["precision@3", "top1_score"], ascending=False).head(4)
    bad = main_df.sort_values(["precision@3", "top1_score"]).head(4)
    answers = answers_df[answers_df["method"] == best_method].set_index("id")

    def example(row):
        a = answers.loc[row["id"]]
        return (f"- **{row['id']}: {row['question']}**\n"
                f"  - Gold: `{row['gold']}`\n"
                f"  - Retrieved (top 3): {row['top3']}\n"
                f"  - precision@3 = {row['precision@3']:.2f}, top-1 score = {row['top1_score']}\n"
                f"  - Answer: {a['answer']}\n")

    n = len(answers)
    lines = [
        "# Retrieval Evaluation Report - Document Navigator\n",
        "## Setup",
        "- PDFs: 10 (synthetic sample data pack, 1 page each)",
        f"- Chunking compared (characters): {', '.join(f'{c}/{o}' for c, o in CONFIGS)} (size/overlap)",
        "- Retrieval compared: **vector** (FAISS cosine similarity) and **hybrid** "
        "(BM25 keyword search + vector search, combined with Reciprocal Rank Fusion)",
        f"- Chunking used by the app: {main}",
        "- Embeddings model: OpenAI text-embedding-3-small (cosine similarity)",
        "- Vector index: FAISS IndexFlatIP on L2-normalised vectors",
        f"- Evaluation set: {n} questions with gold citations (eval/eval_set.csv)\n",
        "## Metrics",
        "- **precision@k**: share of the top-k retrieved chunks that come from the gold file.",
        "- **hit@k** (recall@k in the data pack): 1 if any of the top-k chunks comes from the gold file.\n",
        summary.round(3).to_markdown(),
        "\n![precision@k](eval/precision_at_k.png)\n",
        "Note: each PDF is only one short page, so it produces just a few chunks. With 600-character chunks a file "
        "is a single chunk, so precision@3 can be at most 0.333 even when retrieval is perfect. hit@k is the fairer "
        "measure of whether the right document was found; precision@k shows how much noise comes with it.\n",
        f"## Answer checks (chunking {main})",
        "| method | citation correct | key-phrase match | refused |",
        "|---|---|---|---|",
        *[f"| {m} | {int(r['citation_correct'])}/{n} | {int(r['key_phrase_match'])}/{n} | {int(r['refused'])}/{n} |"
          for m, r in answer_summary.iterrows()],
        "",
        f"## Examples (Good, {best_method} retrieval)",
        *[example(r) for _, r in good.iterrows()],
        f"## Examples (Failures / weakest, {best_method} retrieval)",
        *[example(r) for _, r in bad.iterrows()],
        "## What changed to improve retrieval",
        previous_what_changed(),
    ]
    with open("retrieval_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    eval_df = pd.read_csv(EVAL_FILE)

    print("Evaluating retrieval for each chunking setting and method...")
    retrieval_df = evaluate_retrieval(eval_df)
    summary = retrieval_df.groupby(["config", "method"])[METRICS].mean()
    order = [(f"{c}/{o}", m) for c, o in CONFIGS for m in METHODS]
    summary = summary.loc[order]
    print(summary.round(3), "\n")

    print("Checking answers with the app's chunking, for each method...")
    answers_df = evaluate_answers(eval_df)
    print(answers_df.groupby("method")[["citation_correct", "key_phrase_match", "refused"]].sum(), "\n")
    print("Failures:")
    print(answers_df.loc[~answers_df["citation_correct"], ["method", "id", "citations"]], "\n")

    retrieval_df.to_csv("eval/retrieval_results.csv", index=False)
    answers_df.to_csv("eval/answer_results.csv", index=False)
    save_plot(summary)
    write_report(retrieval_df, summary, answers_df)
    print("Saved: eval/retrieval_results.csv, eval/answer_results.csv, eval/precision_at_k.png, retrieval_report.md")
