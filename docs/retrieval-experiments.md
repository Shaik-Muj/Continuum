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

## Fine-tuned reranker on the local harness (ran 2026-12-13)
Same harness and data, with `--reranker <model folder>` pointing at the Kaggle "Retriever-FineTuning" v7 and v8 outputs. `bge_rerank` = bge_instr's top 20, re-sorted by the reranker: the stage planned for production.

| bge_instr top 20, re-sorted by | R@1 | R@5 | MRR | paraphrase MRR (n=11) | vs bge_instr |
|---|---|---|---|---|---|
| nothing (bge_instr, production) | 0.760 | 0.840 | 0.835 | 0.548 | baseline |
| bge-reranker-base | 0.720 | 0.815 | 0.807 | 0.606 | +7 / −11 |
| **v7** | 0.880 | 0.913 | **0.922** | 0.780 | +11 / −4 |
| v8 | 0.880 | 0.907 | 0.920 | 0.773 | +11 / −4 |

- v7 and v8 rank the first relevant memory identically on 49 of 50 queries. Paraphrased queries gain most: right first on 8 of 11, up from 4.
- The 4 losses: "Where do I work?" is 34th in bge_instr, outside the 20 the reranker sees. Two drop from 1st to 2nd behind the office-days memory. "What fitness goal do I have?" drops from 1st to 3rd behind the career-goal memory.
- 50 synthetic queries: +11 / −4 has a two-sided sign-test p ≈ 0.12. Real usage queries are the real check.
- The fine-tuned models output raw logits (about −11 to +12), not 0–1. With the original 5 no-answer queries, v7's top scores were all ≤ −7.8; that was too few and too easy. See the cutoff section below.
- The original MiniLM (before fine-tuning) hasn't been run here, so how much of the gain comes from fine-tuning rather than the base model is unmeasured.

## Reranker cutoff (ran 2026-12-16)
The harness gained 15 more no-answer queries (now 20), most of them near misses: a memory shares the topic without answering ("What was my IELTS score?" next to the IELTS requirement). `--rerank-cutoffs` prints what a minimum v7 score does to `bge_rerank`'s top 5:

| min score | answerable: right memory returned | wrong memories per answerable query | wrong memories per no-answer query | no-answer: nothing returned |
|---|---|---|---|---|
| none | 49/50 | 3.78 | 5.00 | 0/20 |
| **−10** | 48/50 | 2.84 | 2.80 | 2/20 |
| −9 | 48/50 | 2.56 | 2.15 | 5/20 |
| −8 | 47/50 | 2.40 | 1.60 | 8/20 |
| −4 | 45/50 | | | 13/20 |
| 0 | 41/50 | | | 16/20 |

- Chosen: −10. Every cutoff from −10 up loses "What fitness goal do I have?" (−10.2). From −8.8 up it also loses "What should someone know before cooking a meal for me?" (the peanut allergy), so −10 keeps a margin below it.
- No cutoff separates near-miss no-answer queries: "Which company does my cousin work for?" scores +7.9 and "What was my IELTS score?" +7.8, as high as real answers. Those need the LLM to say the fact isn't recorded.
- The value is specific to v7's score scale; another reranker needs its own sweep. The 15 new queries were written by the same author as the memories.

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
| v8 | v7 + the user's request as a wrong answer | 0.805; vs original +47 / −6 questions |

- Weak spot: single-session-assistant questions, where the answer is something the AI said earlier. MRR 0.579 on 21 questions. v7's diagnosis: the model ranks the user's own lines too high (a user line came first on 9 of 21, up from 4).
- v8 adds the user's request right before each assistant answer as a wrong answer (`ASSISTANT_REQUEST_NEGATIVES`). It fixed the weak spot (0.579 → 0.768; right first 7 → 13 of 21) but the other 169 questions lost (right first 130 → 119), so overall fell to 0.805. Explainer: `docs/shortcut-learning.md`.
- Not done: the 300-question test split has never been scored with a fine-tuned model, and it isn't fully blind: the base models were picked using all 500 questions.
