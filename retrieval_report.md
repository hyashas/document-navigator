# Retrieval Evaluation Report - Document Navigator

## Setup
- PDFs: 10 (synthetic sample data pack, 1 page each)
- Chunking compared (characters): 150/30, 300/50, 600/100 (size/overlap)
- Retrieval compared: **vector** (FAISS cosine similarity) and **hybrid** (BM25 keyword search + vector search, combined with Reciprocal Rank Fusion)
- Chunking used by the app: 150/30
- Embeddings model: OpenAI text-embedding-3-small (cosine similarity)
- Vector index: FAISS IndexFlatIP on L2-normalised vectors
- Evaluation set: 15 questions with gold citations (eval/eval_set.csv)

## Metrics
- **precision@k**: share of the top-k retrieved chunks that come from the gold file.
- **hit@k** (recall@k in the data pack): 1 if any of the top-k chunks comes from the gold file.

|                       |   precision@3 |   precision@5 |   hit@3 |   hit@5 |
|:----------------------|--------------:|--------------:|--------:|--------:|
| ('150/30', 'vector')  |         0.733 |         0.493 |       1 |       1 |
| ('150/30', 'hybrid')  |         0.489 |         0.373 |       1 |       1 |
| ('300/50', 'vector')  |         0.489 |         0.333 |       1 |       1 |
| ('300/50', 'hybrid')  |         0.4   |         0.307 |       1 |       1 |
| ('600/100', 'vector') |         0.333 |         0.2   |       1 |       1 |
| ('600/100', 'hybrid') |         0.333 |         0.2   |       1 |       1 |

![precision@k](eval/precision_at_k.png)

Note: each PDF is only one short page, so it produces just a few chunks. With 600-character chunks a file is a single chunk, so precision@3 can be at most 0.333 even when retrieval is perfect. hit@k is the fairer measure of whether the right document was found; precision@k shows how much noise comes with it.

## Answer checks (chunking 150/30)
| method | citation correct | key-phrase match | refused |
|---|---|---|---|
| hybrid | 14/15 | 14/15 | 0/15 |
| vector | 14/15 | 14/15 | 0/15 |

## Examples (Good, vector retrieval)
- **Q08: What chunk size range is recommended for narrative PDFs in this project?**
  - Gold: `guide_chunking_strategy.pdf:1`
  - Retrieved (top 3): guide_chunking_strategy.pdf:1:c0, guide_chunking_strategy.pdf:1:c2, guide_chunking_strategy.pdf:1:c1
  - precision@3 = 1.00, top-1 score = 0.699
  - Answer: The typical chunk sizes for narrative PDFs range from 500 to 800 tokens [guide_chunking_strategy.pdf:1].

- **Q04: Name two accepted payment methods.**
  - Gold: `policy_payments_security.pdf:1`
  - Retrieved (top 3): policy_payments_security.pdf:1:c0, policy_payments_security.pdf:1:c1, policy_payments_security.pdf:1:c2
  - precision@3 = 1.00, top-1 score = 0.638
  - Answer: Two accepted payment methods include cards and UPI [policy_payments_security.pdf:1].

- **Q13: When should a support issue be escalated to a human agent?**
  - Gold: `guide_support_escalation.pdf:1`
  - Retrieved (top 3): guide_support_escalation.pdf:1:c0, guide_support_escalation.pdf:1:c2, guide_support_escalation.pdf:1:c1
  - precision@3 = 1.00, top-1 score = 0.638
  - Answer: A support issue should be escalated to a human agent when identity verification is required, when the user reports fraud, repeated failed refunds, or threats of legal action [guide_support_escalation.pdf:1].

- **Q01: What is the standard delivery timeline?**
  - Gold: `policy_shipping_returns.pdf:1`
  - Retrieved (top 3): policy_shipping_returns.pdf:1:c1, policy_shipping_returns.pdf:1:c0, policy_shipping_returns.pdf:1:c2
  - precision@3 = 1.00, top-1 score = 0.565
  - Answer: The standard delivery takes 3–6 business days depending on location [policy_shipping_returns.pdf:1].

## Examples (Failures / weakest, vector retrieval)
- **Q06: What is one benefit of citations in a RAG assistant?**
  - Gold: `guide_rag_basics.pdf:1`
  - Retrieved (top 3): guide_system_prompting.pdf:1:c0, guide_rag_basics.pdf:1:c0, guide_evaluation_metrics.pdf:1:c1
  - precision@3 = 0.33, top-1 score = 0.535
  - Answer: Citations improve trust and enable verification of claims in a RAG assistant [guide_rag_basics.pdf:1].

- **Q14: What is a system prompt used for?**
  - Gold: `guide_system_prompting.pdf:1`
  - Retrieved (top 3): guide_system_prompting.pdf:1:c0, guide_logging_monitoring.pdf:1:c1, guide_support_escalation.pdf:1:c0
  - precision@3 = 0.33, top-1 score = 0.657
  - Answer: A system prompt is used to define role, tone, and non-negotiable constraints in a RAG assistant [guide_system_prompting.pdf:1].

- **Q09: Why use chunk overlap?**
  - Gold: `guide_chunking_strategy.pdf:1`
  - Retrieved (top 3): guide_rag_basics.pdf:1:c1, guide_chunking_strategy.pdf:1:c2, guide_chunking_strategy.pdf:1:c0
  - precision@3 = 0.67, top-1 score = 0.519
  - Answer: Chunk overlap can improve recall but increases index size [guide_rag_basics.pdf:1].

- **Q07: What does Precision@k measure?**
  - Gold: `guide_evaluation_metrics.pdf:1`
  - Retrieved (top 3): guide_evaluation_metrics.pdf:1:c0, guide_evaluation_metrics.pdf:1:c1, guide_chunking_strategy.pdf:1:c2
  - precision@3 = 0.67, top-1 score = 0.535
  - Answer: Precision@k measures how many of the top-k retrieved chunks are relevant [guide_evaluation_metrics.pdf:1].

## What changed to improve retrieval
1. **Compared three chunk sizes** (150/30, 300/50, 600/100 characters). All found the right document for
   every question (hit@3 = 1.0), but precision@3 rose from 0.333 (600) to 0.489 (300) to **0.733 (150)**.
   With 600-character chunks each PDF is a single chunk, so at most one of the top 3 can come from the right
   file. **The app was switched from 300/50 to 150/30.**
2. **Fixed the citation format.** The model sometimes cited chunk IDs (e.g. `[file.pdf:1:c1]`) instead of
   `[filename:page]`, so the checker could not verify them. A normalisation step now rewrites every citation
   to the `[filename:page]` format.
3. **Low-confidence threshold of 0.30.** Relevant questions scored roughly 0.4-0.65 and off-topic ones
   (e.g. "What is the capital of France?") scored below 0.2, so 0.30 separates them. No eval question was
   wrongly refused.
4. **Remaining failure (Q09: "Why use chunk overlap?").** Overlap is discussed in two documents:
   guide_rag_basics.pdf and the gold guide_chunking_strategy.pdf. The assistant answered correctly from the
   first, but the eval set accepts only one gold file, a limitation of single-gold evaluation.
5. **Tested hybrid retrieval (BM25 + vector, Reciprocal Rank Fusion).** It did not help on this data: with
   150/30 chunks precision@3 fell from 0.733 (vector) to 0.489 (hybrid), and answers were identical (14/15 for
   both). The questions are paraphrased, so meaning matters more than exact keywords, and short chunks share
   common words like "days" across files. **Vector search stays the default**; hybrid remains an option in the app.

**Next steps:** weighted hybrid fusion (favouring vectors), a reranker, multiple gold citations per question,
and chunking by numbered points instead of fixed character counts.
