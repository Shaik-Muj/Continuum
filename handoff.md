# Continuum handoff

Last updated 2026-12-13. Each claim says how it was checked: **ran** (command run that day), **code** (read in the file) or **unverified**.

## What it is
A personal memory layer for AI assistants: store facts about the user, find the relevant ones for a new message, and pass them to a local LLM. Everything runs locally: FastAPI, Postgres, Chroma, Hugging Face models. Nobody uses it yet, including the owner.

## Run it
From `backend/`, with the venv in `backend/.continuum` and `HF_HUB_OFFLINE=1` set:
- API: `.continuum\Scripts\python.exe -m uvicorn main:app` (ready after ~70 s, because Qwen loads at import; ran)
- Retrieval eval: `.continuum\Scripts\python.exe evaluation\evaluate_retrieval.py` (~1 min, doesn't touch the DB; ran)
- DB: `.continuum\Scripts\python.exe -m alembic current` → `4570ea45badf (head)` (ran)
- Reranking: set `RERANKER_MODEL` in `backend/.env` to the fine-tuned model folder (the `continuum-memory-reranker/` output of Kaggle "Retriever-FineTuning" v7). Unset = plain BGE.

## What works (ran 2026-12-09)
- `GET /` returns 200. With a valid token, `GET /memory`, `GET /search` and `POST /chat/` return 200. Chat answered "Where do I work?" correctly in 8.6 s with local Qwen2.5-1.5B.
- Eval harness: the production pipeline `bge_instr` scores MRR 0.835 on 65 memories / 50 queries. Re-run 2026-12-13 with the same result; with the v7 reranker added (`bge_rerank`), 0.922.
- With `RERANKER_MODEL` set (ran 2026-12-13): API ready in 26 s; `/search` and `/chat/` return 200 and results come back in the reranker's order. The reranker adds ~15 ms per search on the GPU (median 32 vs 17 ms).
- **Unverified** (not run because they write to the DB): `/register`, `/login`, `POST /memory`, `DELETE /memory/{id}`, `scripts/reindex_memories.py`.

## What's broken
The open items under "Quick fixes first", plus:
- No endpoint calls `build_context` (`services/context_service.py`), so only `relevant_memories` gets filled. `services/prompt_service.py` is unused (code).
- `backend/test_*.py` are print scripts with no asserts, tied to user 1's data. A `.pyc` file is tracked in `mcp-server/__pycache__/` (code).
- `core/embedding.py` and `core/huggingface_llm.py` don't pass `local_files_only`, so without `HF_HUB_OFFLINE=1` they may try to download (code).

## Retrieval
Production (`services/embedding_service.py`): bge-small-en-v1.5 with the BGE query instruction, cutoff 0.4, top 5. With `RERANKER_MODEL` set, BGE's top 20 are re-sorted by the reranker first (code, ran). Plain BGE is weak on paraphrased queries: MRR 0.548 vs 0.916 on lexical ones (ran). Full results and sources: `docs/retrieval-experiments.md`.
- Our fine-tuned MiniLM reranker (Kaggle "Retriever-FineTuning" v7) beats it on the local harness: BGE's top 20 re-sorted by v7 scores MRR 0.922 vs 0.835, +11 / −4 queries; paraphrased queries 0.548 → 0.780 (ran 2026-12-13). Only 50 synthetic queries, so real usage is the real check.
- v8 (shortcut fix, `docs/shortcut-learning.md`) ties v7 on the harness (0.920) and is lower on LongMemEval (0.805 vs 0.816, unverified, Kaggle output), so v7 is the one to ship.
- Every other idea scored below plain BGE on the harness: BM25, RRF, bge-reranker-base, doc2query.
- Still wrong on live data: "Where do I work?" ranks the Masters memory above the Infor one, with or without the reranker (ran). The Infor memory never says "work", so this needs fact extraction when memories are saved, not a better ranker.

## Files that matter
- `backend/services/embedding_service.py`: production retrieval. `services/chat_service.py`: retrieval + prompt + LLM behind `/chat/`.
- `backend/core/reranker.py`: the cross-encoder. Search loads it at startup when `RERANKER_MODEL` is set; the harness picks one with `--reranker` (code).
- `backend/evaluation/evaluate_retrieval.py` + `retrieval_dataset.json`: local harness. **The data is synthetic.** Once the owner uses Continuum daily, add real usage queries as eval cases.
- `notebooks/`: the Kaggle notebooks. `mcp-server/`: MCP tools that call the API. `docs/retrieval-experiments.md`: every retrieval result so far.
- Local only, listed in `.git/info/exclude`; never commit them: `backend/preview/`, `kaggle output/`.
- Git: everything is on `master` (PR #1, `feat/retriever-notebooks`, merged 2026-12-13). Branch from `master` for new work.

## Quick fixes first
1. ~~**Secrets.**~~ **Done 2026-12-13 (ran):** the `print` lines in `backend/alembic/env.py` that showed `DATABASE_URL` are gone, and the Postgres password was changed. The old password in a public commit is now rejected, so history doesn't need rewriting. `SECRET_KEY` and `.env` were never committed (checked 2026-12-09).
2. ~~**MCP client auth.**~~ **Done 2026-12-13:** `mcp-server/continuum_client.py` logs in with `CONTINUUM_EMAIL` and `CONTINUUM_PASSWORD` from `mcp-server/.env` (template: `.env.example`), sends the token on every call, and logs in again after a 401. The `demo-id` user_id is gone. Ran against the live API (token, wrong password, expired token, MCP protocol), and the owner's real login returned all 3 memories (2026-12-14). To use it from Claude Code, with the API running: `claude mcp add continuum -- <repo>\backend\.continuum\Scripts\python.exe <repo>\mcp-server\server.py`.
3. ~~**Similarity cutoff.**~~ **Done 2026-12-16 (ran):** with the reranker on, `RERANK_MIN_SCORE=-10` drops results v7 scores as clearly unrelated. On the harness (now 20 no-answer queries) it cuts the wrong memories passed to the LLM from 3.8 to 2.8 per answerable query and from 5.0 to 2.8 per no-answer query, and loses 1 of 49 right memories. No cutoff catches near-miss no-answer questions ("Which company does my cousin work for?" scores +7.9), so the LLM must still say "not recorded". Live: "What is my blood type?" now returns nothing, and chat says it can't tell. The 0.4 BGE cutoff still rejects nothing.
4. **`requirements.txt`.** There isn't one, so the venv can't be rebuilt (code). Generate it from `backend/.continuum`. Torch is `2.10.0+cu130` (ran `pip list`), so it needs the PyTorch CUDA wheel index, not PyPI.

## Next 3 steps (decided 2026-12-09)
1. ~~Run the v7 reranker on the local harness, by Sun 2026-12-13.~~ **Done 2026-12-13:** 0.922 vs 0.835, so retrieval isn't frozen. The model folders live outside the repo (not on C:, it's full). The original MiniLM still hasn't been run on the harness; ask before downloading it.
2. ~~Add v7 as a stage after BGE in `find_similar_memories`.~~ **Done 2026-12-13 (ran):** BGE's top 20 above the cutoff, re-sorted by v7, top 5 returned. Next for retrieval: the cutoff (quick fix 3).
3. **Make it usable.** With the quick fixes done, use Continuum daily, add your real queries to the harness, then get one other person on it before the 2027-02-01 checkpoint.
