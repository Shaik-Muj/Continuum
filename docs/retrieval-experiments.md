# Retrieval experiments

The detail behind the summary in `handoff.md`. **ran** = command run on the date given. **unverified** = a number from Kaggle output or session notes, not reproduced from this repo.

## Production pipeline
`backend/services/embedding_service.py`: bge-small-en-v1.5, with the BGE query instruction added to queries only. Chroma cosine search, top 5, similarity cutoff 0.4.

## Local harness (ran 2026-12-09)
`backend/evaluation/evaluate_retrieval.py` on `retrieval_dataset.json`: 65 one-line memories, 50 queries (39 lexical, 11 paraphrase) and 5 no-answer queries. **The data is synthetic.** Real usage queries get added once the owner uses Continuum daily.

| pipeline | R@1 | R@5 | MRR | vs bge_instr |
|---|---|---|---|---|
| bm25 | 0.520 | 0.668 | 0.630 | +5 / −20 |
| bge (no instruction) | 0.740 | 0.830 | 0.823 | +1 / −6 |
| **bge_instr (production)** | 0.760 | 0.840 | **0.835** | baseline |
| rrf (BGE + BM25) | 0.740 | 0.742 | 0.796 | +5 / −11 |
| rrf_instr | 0.760 | 0.742 | 0.808 | +5 / −11 |
| rrf_rerank (bge-reranker-base) | 0.700 | 0.815 | 0.803 | +6 / −12 |
| rerank_all (bge-reranker-base) | 0.660 | 0.793 | 0.774 | +7 / −12 |

- Paraphrased queries are the weak spot: bge_instr MRR 0.548 (n=11) vs 0.916 lexical (n=39). RRF helps lexical queries (0.966) but wrecks paraphrased ones (0.246).
- Cutoff: for answerable queries, the best relevant memory scores median 0.700 (range 0.436–0.877). The top result for a no-answer query scores median 0.514 (range 0.494–0.536). At 0.4 the cutoff keeps all 70 relevant memories and rejects 0 of 5 no-answer queries. The ranges overlap, so no single cutoff separates them cleanly.

## Dropped
- doc2query: Qwen2.5-1.5B wrote 5 questions per memory, and search matched against the best of them. MRR 0.754 vs 0.823 for bge at the time, because the generated questions were off-target. Code deleted, never committed (unverified, Oct 2026 notes).

## LongMemEval on Kaggle (unverified, Kaggle output only)
`notebooks/longmemeval_kaggle.ipynb` on LongMemEval-S, where the memories are long multi-session chat turns:
- bge-small MRR 0.623. e5-base (0.636) and bge-base (0.635) weren't worth switching to. BM25 scored 0.655.
- bge-small + the ms-marco-MiniLM-L6-v2 reranker: 0.737. With bge-reranker-base: 0.692.
- Abstention AUROC was at most ~0.77, so score cutoffs couldn't reliably detect "not in history" there either.

## Own reranker fine-tune (unverified, Kaggle "Retriever-FineTuning" output)
- Data: `notebooks/memory_training_data_kaggle.ipynb`. Qwen2.5-7B generated the questions from Conversation Chronicles, Synthetic-Persona-Chat and oasst2: 2 shards, 11,736 examples after removing duplicates. LongMemEval's own sources (ShareGPT, UltraChat) were avoided.
- Training: `notebooks/reranker_training_kaggle.ipynb`, a listwise fine-tune of ms-marco-MiniLM-L6-v2. Scored on LongMemEval dev: 190 answerable and 10 abstention questions.

| run | change | dev MRR |
|---|---|---|
| original MiniLM | none | 0.725 |
| shard 0, 1 epoch | first fine-tune | 0.759 (log read 2026-12-09: untracked `download (1).txt`) |
| v4 | 2 epochs | 0.758, no gain |
| v5 | + long wrong replies as negatives | 0.810 |
| v6 | + shard 1 | 0.816 |
| v7 | v6 + diagnosis | 0.816; vs original +53 / −14 questions |

- Weak spot: single-session-assistant questions, where the answer is something the AI said earlier. MRR 0.579 on 21 questions. v7's diagnosis: the model ranks the user's own lines too high (a user line came first on 9 of 21, up from 4). The v8 fix, adding the user's request as a wrong answer, is designed but parked (2026-12-09).
- Not done: never scored on the local harness, not used in the app. The 300-question test split has never been scored with a fine-tuned model, and it isn't fully blind: the base models were picked using all 500 questions.
