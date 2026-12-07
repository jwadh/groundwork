# Groundwork

**An AI assistant that answers questions from company documents: grounded in sources, permission-aware, and measured with evals.**

Built step by step as a hands-on project in how production RAG assistants work: retrieval, citations, access control, declining when unsure, and an evaluation loop that drives every change.

> Sample data is for a fictional outdoor-gear company, **Trailhead Outfitters**: policies, product specs, a confidential HR document, and a sales database.

---

## What it does

```text
Q (bob, store associate): Can I bring back a jacket I already wore?
A: Items that show signs of use are eligible for store credit only, at the store
   manager's discretion [2]. A full refund applies only to unused items returned
   within 30 days with original tags and packaging [1].
   [1] Customer Return Policy > Standard returns
   [2] Customer Return Policy > Used or damaged items

Q (bob): How much commission do sales reps earn?
A: I couldn't find this in the documents available to you.     <- HR-only document, never retrieved

Q (hana, HR partner): How much commission do sales reps earn?
A: Sales reps earn 6% commission on net revenue up to quota and 9% above quota [1].
```

## How it works

```mermaid
flowchart LR
    Q[Question + user] --> P[Permission filter<br/>user's spaces only]
    P --> S[Hybrid search<br/>BM25 + embeddings, RRF]
    S --> R[Re-ranker<br/>cross-encoder, top 10]
    R --> C{Confident?}
    C -- no --> D[Decline<br/>no LLM call]
    C -- yes --> L[LLM answers ONLY<br/>from numbered sources]
    L --> A[Answer + citations]
```

| Design decision | Why |
|---|---|
| **Chunk by document section**, never split tables or lists | Blind fixed-size chunks cut a spec table in half |
| **Hybrid search** (keyword + meaning) | Keyword nails exact codes like `TENT-SUM-2P`; meaning finds "how heavy" → "packed weight" |
| **Cross-encoder re-ranker** on the top 10 | Reads question and chunk together; fixed a paraphrase miss (see below) |
| **Permissions enforced inside retrieval**, before ranking | A prompt is not a security control: in testing, the model shared a "do not share" document when it was in the prompt |
| **Decline before calling the LLM** when the best match is weak | Safer and cheaper; threshold chosen from eval data, not guessed |
| **Answer only from numbered sources, cite every claim** | Grounding + auditability; the LLM may say "I couldn't find this" |

## Evaluation

A golden set of **24 questions** across 7 categories (lookup, paraphrase, exception, multi-part, exact code, unanswerable, permission), each with expected chunks, required facts, and forbidden text.

Three layers, cheapest first:
1. **Retrieval:** did search find the right chunk? (recall@4, MRR; no LLM)
2. **Decline threshold:** sweep thresholds; refuse junk without refusing real questions (no LLM)
3. **Answers:** code checks (required facts, leaks, correct declines) + **LLM-as-judge** for faithfulness and correctness

### Results

| | Before (hybrid search) | After (+ re-ranker, top 5) |
|---|---|---|
| Answer evals passing | 23 / 24 (96%) | **24 / 24 (100%)** |
| Paraphrase answers | 3 / 4 | **4 / 4** |
| Retrieval MRR (hybrid) | 0.84 | **0.91** |
| Permission leaks | 0 | **0** |

**Decline threshold:** at 0.60, **0% wrong refusals** and **62%** of should-decline questions caught before any LLM call. At 0.65, real questions start getting refused.

### Debugging story: q06

*"Can I bring back a jacket I already wore?"* failed: the answer implied worn items can't be returned at all, missing **store credit**.

1. **Diagnosed with stage-by-stage evals:** the judge rated it *faithful but partial*, and retrieval evals showed the right chunk was never retrieved. **A search problem, not a model problem.**
2. **First fix (send 5 chunks instead of 4):** no change. A closer look showed the chunk ranked **#6**, because keyword search over-weighted the word "jacket".
3. **Second fix (cross-encoder re-ranker):** hybrid MRR rose 0.84 → 0.91, and q06 passed, with no regressions.

### Known limitations (honest notes)
- **q06 retrieval is still marginal:** the right chunk lands just inside the top 5, not the top 4. Next experiments: a stronger re-ranker (`bge-reranker-base`) and query rewriting.
- **Semantic-only search scored best on this small set** (MRR 0.95). With 24 questions over a tiny corpus, that's one question of difference, not enough to drop keyword search, which matters for exact IDs at scale.
- **The judge is currently the same model as the assistant.** A stronger, separate judge model (`JUDGE_MODEL` in `.env`) and human calibration of the judge are next.

---

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env          # macOS/Linux: cp .env.example .env, then add your API key
python scripts/build_warehouse.py

python step4_ask.py "how heavy is the summit tent"        # ask a question
python step5_permissions.py bob "what are the commission rates"
python step6_evals.py --answers                           # full eval report
```

Works with **Anthropic, OpenAI, or AWS Bedrock** (set `LLM_PROVIDER` in `.env`). Embeddings and re-ranking run **locally and free** via `fastembed`.

## Project structure

```text
assistant/
  documents.py     load documents + metadata (title, permission space)
  chunking.py      section-aware chunking
  search.py        BM25, embeddings, hybrid (RRF), cross-encoder re-ranker
  permissions.py   users -> allowed spaces (fail closed)
  answer.py        retrieval + decline + grounded prompt + citations
  evals.py         retrieval eval, threshold sweep, answer eval + LLM judge
  llm.py           one wrapper for Anthropic / OpenAI / Bedrock
data/
  docs/            sample documents, each tagged with a permission space
  golden_set.json  24 eval questions
  users.json       users and their spaces
step1_check.py ... step6_evals.py   runnable demos, one per build step
```

## Roadmap

| Step | | Status |
|---|---|---|
| 1-5 | Setup, chunking, hybrid search, cited answers, permissions + declining | ✅ |
| 6 | Golden set, eval harness, LLM judge, re-ranker | ✅ |
| 7 | **Questions on sales data:** the LLM plans, SQL calculates ("the LLM never does the math") | next |
| 8 | Router for mixed questions (numbers + documents) | |
| 9 | Semantic layer: field descriptions, synonyms, business glossary | |
| 10 | Chat UI + feedback loop into the golden set | |
