# Shortcut learning in the reranker, and the v8 fix

Why the fine-tuned reranker fails on "what did you tell me?" questions, and why v8 adds the user's own request as a wrong answer. Numbers come from the Kaggle runs v6/v7 and a local audit of the training files (2026-12-07). Full run history: `docs/retrieval-experiments.md`.

## What shortcut learning is
**A model learns an easy cue that happens to match the right answer in its training data, instead of the skill you wanted.** It scores well until it meets a case where the cue and the truth disagree, and then it fails confidently.

The classic picture: a child shown dogs only on grass, and "not a dog" only indoors, learns "grass = dog" and calls a cat on grass a dog. Real cases include the Clever Hans horse (it read its trainer's body language, not the arithmetic), image models that recognised cows by the green pasture, and chatbot reward models that learned "longer = better" and "agreeing = better".

## Our shortcut
| | |
|---|---|
| the skill we wanted | does this line **contain** the information asked for? |
| the cue it learned | does this line **sound like a person**? ("I…", "my…", "give me…") |
| why | in training, the two agreed about 96% of the time |
| where it breaks | "what did *you* tell me?" questions, where the user's own request sounds right but isn't |

## How we found it
1. **The overall score looked fine.** Dev MRR 0.816 vs 0.725 for the original MiniLM.
2. **The breakdown by question type didn't.** single-session-assistant (the answer is something the AI said) fell from 0.671 to 0.579, on 21 questions.
3. **The v7 diagnosis showed what came first** on those 21 questions. A user line won 9 times, up from 4 with the original model. Long assistant replies won less often (8 → 5), so "long text = wrong" was ruled out. In 6 of the 10 questions that got worse, the winner was a user line, e.g. the request "give me the refining processes at 3 CITGO refineries" beat the 2,300-character answer.

## Why the model learned it
**The training mix.** In 11,288 of 11,736 examples (96.2%) the right answer is a person's own line. In 448 (3.8%) it is an assistant reply. And about 22,600 long assistant replies were added as wrong answers (v5's fix for long replies winning). So assistant-sounding text was wrong far more often than it was right.

**How training learns (softmax cross-entropy).** For each practice question the model gives every line a raw score (a **logit**). **Softmax** turns the scores into shares that add up to 100%. The **cross-entropy** penalty depends only on the share the right line got. Each training step pushes the right line up by (100% − its share), and pushes each wrong line down by its own share. So the model learns only from wrong lines that fool it. A wrong line it already gives 1% gets almost no push.

**No practice question ever broke the cue.** To learn "a person-sounding line can be wrong", a group needs an assistant answer marked right **and** an on-topic person line marked wrong. Counting the real training groups:

| groups | has that pair? |
|---|---|
| 11,288 personal-fact groups | no: the right answer is a person's line |
| 271 assistant groups with no wrong lines of their own | no: random fillers from other chats ("I have two cats"), which the model already gives ~1% |
| 111 assistant groups with assistant-only wrong lines | no |
| 66 assistant groups with an earlier user turn as a wrong line | **yes** |

That's 66 of 11,736 groups (0.6%). The request right before the answer was a wrong line in **0 of 448**, because the data notebook skips lines next to the answer.

## The fix: v8
Use training examples where the cue gives the wrong answer (in research terms, counterfactual or contrast examples). In each of the 448 assistant-answer groups, add the user's request as a wrong line: an assistant answer marked right, next to a person-sounding request on the same topic marked wrong. Voice can't separate them, so the model has to check which line holds the information.

**How it's built** (`notebooks/reranker_training_kaggle.ipynb`, switch `ASSISTANT_REQUEST_NEGATIVES`):
1. Stream the same OpenAssistant conversations the data notebook used, rebuilt the same way (the highest-ranked reply at each step).
2. Find each example's answer and take the user turn right before it. The audit matched all 448.
3. Use only requests under 300 characters: 413 of 448. Short requests ask for information and can't contain the answer. Long ones can carry pasted material, e.g. 8,374 characters of code "to convert", where the answer is the same code converted.
4. Add the request on top of the group's 7 wrong lines.

**Why not the usual 95% similarity guard?** It skips any wrong line that bge-small scores close to the answer, to avoid marking a correct line wrong. Here it would skip 288 of the 448 requests. bge-small measures topic, and the request is on exactly the answer's topic; it even ranks the request above the answer in 200 of 448. Example: "Is a thumb war violent?" scores 0.811 against the question, the real answer 0.820. The guard would throw away the most confusing requests, which are the ones the model most needs. **Lesson: a filter built on a proxy (topic similarity) can silently remove the exact examples you need.**

## How we'll know it worked
Predictions, written before the run:
- A user line wins fewer times on the 21 assistant questions: 9 → 5 or fewer.
- single-session-assistant MRR rises above 0.579.
- Overall dev MRR stays about the same: 0.816 ± 0.01.

**Risk:** many personal facts sit inside requests ("I'm flying to Japan next month, can you suggest…"). If the model learns "request-shaped lines are wrong", single-session-user (0.917) and knowledge-update (0.943) will drop. The per-type table will show it.

**Noise:** with 21 questions, one question moving shifts that type's MRR by up to 0.05. Trust the counts (better/worse, user-line wins) more than the decimals.

**And the real test is still Continuum's own memories.** LongMemEval stores long chat turns. Continuum stores short one-line memories, where every reranker so far has lost to plain bge-small (MRR 0.835). v8 has to pass that test too.

## Result (v8, 2026-12-12)
**The fix worked on its target and cost about as much elsewhere.** 413 requests were added (35 skipped as too long, 0 unmatched).

| LongMemEval dev | v7 | v8 |
|---|---|---|
| assistant questions (21): MRR | 0.579 | **0.768** |
| assistant questions: right answer first | 7 | **13** |
| assistant questions: a user line won | 9 | **3** |
| the other 169 questions: right answer first | **130** | 119 |
| the other 169 questions: MRR | **0.846** | 0.809 |
| overall MRR | **0.816** | 0.805 |
| vs original MiniLM (better / worse) | +53 / −14 | +47 / −6 |

- Predictions: user-line wins 5 or fewer ✓ (3); assistant MRR above 0.579 ✓ (0.768); overall within 0.816 ± 0.01 ✗ (0.805, just outside).
- The drop is spread over knowledge-update (0.943 → 0.902), multi-session (0.901 → 0.853), temporal-reasoning (0.749 → 0.706) and preference (0.579 → 0.541). single-session-user held at 0.917. Training is deterministic (v6 and v7 matched exactly), so the change caused this, not training noise.
- Of the 3 remaining user-line wins, 2 arguably contain the answer: a 3,268-character pasted article, and a user line naming Patagonia. Most remaining misses are near-duplicate assistant replies (gin cocktails vs cocktails in general).

**Lesson: a shortcut is often a real signal applied too broadly.** "Sounds like a person" is right for the 169 user-fact questions and wrong for the 21 assistant ones. Weakening it everywhere fixed the 21 and cost the 169. The ideal model would read the question ("what did *you* say" vs "what did *I* say") and decide which voice to favour; 413 examples weren't enough to teach that.

## The general playbook
| move | where it comes from | ours |
|---|---|---|
| break the score down by type | McCoy et al. 2019 (HANS); Ribeiro et al. 2020 (CheckList) | per-type table, v7 diagnosis |
| add examples where the cue and the truth disagree | Kaushik et al. 2020 (counterfactually augmented data) | **v8** |
| give extra weight to the group the model fails on | Sagawa et al. 2020 (Group DRO); Liu et al. 2021 (Just Train Twice) | `ASSISTANT_REPEAT` |
| make sure "wrong" lines are really wrong | Qu et al. 2021 (RocketQA) | false-negative checks, length guard |
| background | Geirhos et al. 2020, *Shortcut Learning in Deep Neural Networks* | |

## Glossary
- **Logit:** the raw score the model gives one (question, line) pair. Any number; higher = more likely the answer.
- **Softmax:** turns a group's logits into shares that add up to 100% ("which one wins?"). Used when exactly one line is right.
- **Sigmoid:** turns one logit into a 0–100% yes/no on its own ("is this one right?"). Used when several items can be right at once.
- **Cross-entropy:** the penalty, −ln(share given to the right line). 99% → 0.01, 50% → 0.69, 1% → 4.6.
- **Hard negative:** a wrong line that looks right. It gets the biggest push, so it teaches the most.
