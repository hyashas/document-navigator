# Retrieval Evaluation Report - Document Navigator

## Setup
- PDFs: 10 (synthetic sample data pack, 1 page each)
- Chunking compared (characters): 150/30, 300/50, 600/100 (size/overlap)
- Setting used by the app: 150/30
- Embeddings model: OpenAI text-embedding-3-small (cosine similarity)
- Vector index: FAISS IndexFlatIP on L2-normalised vectors
- Evaluation set: 15 questions with gold citations (eval/eval_set.csv)

## Metrics
- **precision@k**: share of the top-k retrieved chunks that come from the gold file.
- **hit@k** (recall@k in the data pack): 1 if any of the top-k chunks comes from the gold file.

| config   |   precision@3 |   precision@5 |   hit@3 |   hit@5 |
|:---------|--------------:|--------------:|--------:|--------:|
| 150/30   |         0.733 |         0.493 |       1 |       1 |
| 300/50   |         0.489 |         0.333 |       1 |       1 |
| 600/100  |         0.333 |         0.2   |       1 |       1 |

![precision@k](eval/precision_at_k.png)

Note: each PDF is only one short page, so it produces just a few chunks. With 300-character chunks a file has 2 chunks, so precision@5 can be at most 0.4 even when retrieval is perfect. hit@k is the fairer measure of whether the right document was found; precision@k shows how much noise comes with it.

## Answer checks (setting used by the app)
- Citation correct (gold citation among the answer's citations): 14/15
- Key-phrase match (>= 80% of the gold key phrase's words in the answer): 14/15
- Refused: 0/15

## Examples (Good)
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

## Examples (Failures / weakest)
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
  - precision@3 = 0.67, top-1 score = 0.518
  - Answer: Chunk overlap can improve recall but increases index size [guide_rag_basics.pdf:1].

- **Q07: What does Precision@k measure?**
  - Gold: `guide_evaluation_metrics.pdf:1`
  - Retrieved (top 3): guide_evaluation_metrics.pdf:1:c0, guide_evaluation_metrics.pdf:1:c1, guide_chunking_strategy.pdf:1:c2
  - precision@3 = 0.67, top-1 score = 0.535
  - Answer: Precision@k measures how many of the top-k retrieved chunks are relevant [guide_evaluation_metrics.pdf:1].

## What changed to improve retrieval
- _Fill in after reading the numbers above: which chunk size worked best and why, what you tried (chunk size, overlap, top-k, refusal threshold), and what you would try next (e.g. hybrid BM25 + vector search, a reranker)._
