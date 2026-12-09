# Continuum handoff

Last updated 2026-12-09. Each claim says how it was checked: **ran** (command run that day), **code** (read in the file) or **unverified**.

## What it is
A personal memory layer for AI assistants: store facts about the user, find the relevant ones for a new message, and pass them to a local LLM. Everything runs locally: FastAPI, Postgres, Chroma, Hugging Face models. Nobody uses it yet, including the owner.

## Run it
From `backend/`, with the venv in `backend/.continuum` and `HF_HUB_OFFLINE=1` set:
- API: `.continuum\Scripts\python.exe -m uvicorn main:app` (ready after ~70 s, because Qwen loads at import; ran)
- Retrieval eval: `.continuum\Scripts\python.exe evaluation\evaluate_retrieval.py` (~1 min, doesn't touch the DB; ran)
- DB: `.continuum\Scripts\python.exe -m alembic current` → `4570ea45badf (head)` (ran)

## What works (ran 2026-12-09)
- `GET /` returns 200. With a valid token, `GET /memory`, `GET /search` and `POST /chat/` return 200. Chat answered "Where do I work?" correctly in 8.6 s with local Qwen2.5-1.5B.
- Eval harness: the production pipeline `bge_instr` scores MRR 0.835 on 65 memories / 50 queries.
- **Unverified** (not run because they write to the DB): `/register`, `/login`, `POST /memory`, `DELETE /memory/{id}`, `scripts/reindex_memories.py`.

## What's broken
The four items under "Quick fixes first", plus:
- No endpoint calls `build_context` (`services/context_service.py`), so only `relevant_memories` gets filled. `services/prompt_service.py` is unused (code).
- `backend/test_*.py` are print scripts with no asserts, tied to user 1's data. A `.pyc` file is tracked in `mcp-server/__pycache__/` (code).
- `core/embedding.py` and `core/huggingface_llm.py` don't pass `local_files_only`, so without `HF_HUB_OFFLINE=1` they may try to download (code).

## Retrieval: the roadblock
Production (`services/embedding_service.py`): bge-small-en-v1.5 with the BGE query instruction, top 5, cutoff 0.4. It's weak on paraphrased queries: MRR 0.548 vs 0.916 on lexical ones (ran). Full results and sources: `docs/retrieval-experiments.md`.
- On the local harness (short one-line memories), nothing has beaten plain BGE: BM25, RRF, bge-reranker-base and doc2query all scored lower.
- On LongMemEval (long chat turns), our fine-tuned MiniLM reranker went from 0.725 to 0.816 MRR (unverified, Kaggle output).
- The fine-tuned model has never been run on the local harness, and the app doesn't use it. That's step 1.

## Files that matter
- `backend/services/embedding_service.py`: production retrieval. `services/chat_service.py`: retrieval + prompt + LLM behind `/chat/`.
- `backend/core/reranker.py`: used only by the harness. The model name is hardcoded and the model loads at import.
- `backend/evaluation/evaluate_retrieval.py` + `retrieval_dataset.json`: local harness. **The data is synthetic.** Once the owner uses Continuum daily, add real usage queries as eval cases.
- `notebooks/`: the Kaggle notebooks. `mcp-server/`: MCP tools that call the API. `docs/retrieval-experiments.md`: every retrieval result so far.
- Local only, listed in `.git/info/exclude`; never commit them: `backend/preview/`, `kaggle output/`.
- Git: the work is on `feat/retriever-notebooks`, pushed but not merged into `master`.

## Quick fixes first
1. **Secrets.** Delete the two `print` lines in `backend/alembic/env.py` (lines 15–16) that print `DATABASE_URL`, password included, on every Alembic run (ran). Git history was checked on 2026-12-09: the current `SECRET_KEY` and `.env` were never committed, but an old commit contains the local Postgres password, and the repo is public. Change that password and update `backend/.env`. Once it's changed, the old commit is harmless and history doesn't need rewriting.
2. **MCP client auth.** `mcp-server/continuum_client.py` sends no token, so every tool gets a 401 (ran). Log in once with `POST /login`, send `Authorization: Bearer <token>`, and drop the leftover `user_id: "demo-id"`.
3. **Similarity cutoff.** At 0.4 it rejects 0 of the 5 no-answer queries (ran). Calibrate it on those 5, but expect overlap: their top scores go up to 0.536, while some answerable queries' best match scores only 0.436, and 5 queries is a thin sample. If step 2 adds the reranker, calibrate on the reranker's scores instead.
4. **`requirements.txt`.** There isn't one, so the venv can't be rebuilt (code). Generate it from `backend/.continuum`. Torch is `2.10.0+cu130` (ran `pip list`), so it needs the PyTorch CUDA wheel index, not PyPI.

## Next 3 steps (decided 2026-12-09)
1. **Run the v7 reranker on the local harness. Time-boxed to one session, done by Sun 2026-12-13.** Get the `continuum-memory-reranker/` folder from the "Retriever-FineTuning" v7 output (not onto C:, it's full), add a `--reranker <path>` option to the harness, then run it. The original MiniLM isn't cached locally (its cache folder is empty), so ask before downloading it for the comparison. **If v7 doesn't beat 0.835 MRR by Sunday, freeze retrieval at `bge_instr`.**
2. **If it beats 0.835,** add it as a stage after BGE in `find_similar_memories`. Otherwise retrieval stays frozen. v8 is parked either way.
3. **Make it usable.** With the quick fixes done, use Continuum daily, add your real queries to the harness, then get one other person on it before the 2027-02-01 checkpoint.
