# Document Navigator: A Transparent RAG Assistant

A PDF question-answering system that doesn't just answer, but shows **why**: every answer comes with
`[filename:page]` citations, a retrieval trace (top-k chunks, similarity scores, chunk IDs), and a
refusal when the evidence is too weak. Retrieval quality is measured with precision@k on a labelled
evaluation set.

Built with Python, OpenAI (embeddings + chat), FAISS and Streamlit.

---

## Features

- **RAG pipeline over PDFs:** ingestion → chunking → embedding → FAISS index → retrieval → grounded answer
- **Retrieval traces:** rank, chunk ID, similarity score and text for every retrieved chunk
- **Consistent citations:** every fact is cited as `[filename:page]`; citations that don't point to a
  retrieved chunk are dropped
- **Low-confidence handling:** if the best chunk scores below a threshold (default 0.30), the assistant
  refuses instead of guessing, without calling the LLM
- **Prompt-injection guard:** the system prompt treats retrieved text as untrusted data
- **Evaluation:** precision@3/5 and hit@3/5 across three chunk sizes, answer citation and key-phrase
  checks, and a generated report
- **Hybrid retrieval option:** BM25 keyword search + vector search combined with Reciprocal Rank Fusion,
  evaluated against vector-only retrieval (vector won on this data, so it is the default)
- **Demo app:** Streamlit UI with a vector/hybrid switch and live top-k and threshold sliders

## How it works

```
PDFs ──► load_pdfs() ──► make_chunks() ──► embed_texts() ──► FAISS IndexFlatIP
                                                                   │
Question ──► embed_texts() ──► retrieve(top-k) ◄───────────────────┘
                                   │
                    top score < 0.30?  ── yes ──► refuse ("I couldn't find this in the documents")
                                   │ no
                                   ▼
               LLM answers ONLY from the excerpts, citing [filename:page]
                                   │
                                   ▼
          answer + citations + retrieval trace (rank, chunk ID, score)
```

## Project structure

```
document-navigator/
├── app.py                    # Streamlit demo app
├── notebook.ipynb            # Step-by-step walkthrough with outputs
├── retrieval_report.md       # Evaluation report (precision@k, examples, what changed)
├── requirements.txt
├── data/pdfs/                # 10 sample PDFs (synthetic data pack)
├── eval/
│   ├── eval_set.csv          # 15 questions with gold citations and key phrases
│   ├── retrieval_results.csv # per-question retrieval scores for each chunk size
│   ├── answer_results.csv    # per-question answers and checks
│   └── precision_at_k.png    # chart of precision@k / hit@k
├── index/                    # saved FAISS index + chunk metadata (rebuildable)
└── src/
    ├── ingest.py             # PDF loading, cleaning, chunking
    ├── index.py              # embeddings, FAISS index build/load, retrieval
    ├── hybrid.py             # BM25 + vector hybrid retrieval (Reciprocal Rank Fusion)
    ├── answer.py             # grounded answers, citations, refusal
    └── evaluate.py           # evaluation + report generation
```

## Setup

Requires Python 3.10+ and an OpenAI API key.

**1. Get the code**

```bash
git clone https://github.com/hyashas/document-navigator.git
cd document-navigator
```

(Or open the repository in GitHub Codespaces: **Code → Codespaces → Create codespace on main**.)

**2. (Optional, on your own machine) create a virtual environment**

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

**3. Install the dependencies**

```bash
pip install -r requirements.txt
```

**4. Add your OpenAI API key**

Create a file named `.env` in the project folder containing:

```
OPENAI_API_KEY=sk-your-key-here
```

`.env` is listed in `.gitignore`, so the key is never committed.

## Usage

**Rebuild the index** (only needed after changing the PDFs or the chunk size):

```bash
python src/index.py
```

**Run the demo app:**

```bash
streamlit run app.py
```

Then open the URL it prints (in Codespaces, click **Open in Browser**). The sidebar lets you change
top-k and the refusal threshold, and rebuild the index.

**Try hybrid retrieval on one question:**

```bash
python src/hybrid.py
```

**Ask questions from the terminal:**

```bash
python src/answer.py
```

**Run the evaluation** (writes the CSVs, the chart and `retrieval_report.md`):

```bash
python src/evaluate.py
```

**Re-run the notebook with fresh outputs:**

```bash
jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

## Results

Evaluation on 15 questions with gold citations:

| Chunk size / overlap (chars) | Retrieval | precision@3 | precision@5 | hit@3 | hit@5 |
|---|---|---|---|---|---|
| **150 / 30 (used by the app)** | **vector (default)** | **0.733** | **0.493** | 1.0 | 1.0 |
| 150 / 30 | hybrid | 0.489 | 0.373 | 1.0 | 1.0 |
| 300 / 50 | vector | 0.489 | 0.333 | 1.0 | 1.0 |
| 300 / 50 | hybrid | 0.400 | 0.307 | 1.0 | 1.0 |
| 600 / 100 | vector | 0.333 | 0.200 | 1.0 | 1.0 |
| 600 / 100 | hybrid | 0.333 | 0.200 | 1.0 | 1.0 |

- The right document was retrieved for **every** question (hit@3 = 1.0).
- Smaller chunks gave the best precision, so the app was switched from 300/50 to 150/30.
- Hybrid retrieval (BM25 + vector) lowered precision on this data, so vector-only stays the default; answers were
  identical for both methods.
- Answers: **14/15** cite the gold source and contain the gold key phrase; **0** questions were wrongly refused.

See [`retrieval_report.md`](retrieval_report.md) for success and failure examples and what was changed.

## Design choices

| Choice | Why |
|---|---|
| `text-embedding-3-small` | Cheap, fast and accurate enough for short policy documents |
| FAISS `IndexFlatIP` on normalised vectors | Exact cosine-similarity search; ideal for a small corpus |
| Character chunks with overlap | Simple and transparent; overlap keeps sentences intact across boundaries |
| Refusal threshold 0.30 | Relevant questions scored about 0.4-0.65, off-topic ones below 0.2 |
| Temperature 0 | Repeatable answers for evaluation and demos |
| Vector over hybrid by default | Questions are paraphrased, so meaning beats keyword overlap on this data |

## Limitations and next steps

- Some questions are answered by more than one document, but the evaluation set accepts a single gold
  file (see Q09 in the report). Multi-gold labels would make the evaluation fairer.
- Hybrid retrieval did not help here because the questions are paraphrased and short chunks share common words;
  a weighted fusion (favouring vectors) or a corpus with exact codes and names may change that.
- Next: a reranker, chunking by document structure (numbered points), and support for scanned PDFs (OCR).

## Data

The PDFs in `data/pdfs` are a synthetic, test-only sample data pack provided for the capstone.

## License

MIT, see [LICENSE](LICENSE).
