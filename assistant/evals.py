"""Step 6: measure the assistant with a golden set, instead of guessing.

Three layers, cheapest first:

  1. retrieval_eval()   Did search find the right chunk?  (no LLM, free)
                        Metrics: hit@k, recall@k, MRR, by question category.

  2. threshold_sweep()  What decline threshold balances refusing junk vs.
                        refusing good questions?  (no LLM, free)

  3. answer_eval()      Is the final answer right and safe?  (calls the LLM)
                        - code checks: required facts present, nothing leaked,
                          declined when it should
                        - LLM judge: faithful to the sources? correct vs. the ideal?

Grading retrieval separately from answers tells you WHERE a failure is:
wrong chunk found = fix search. Right chunk found but bad answer = fix the prompt.
"""
from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from .answer import DECLINE_MESSAGE, Assistant
from .llm import LLM
from .permissions import allowed_spaces
from .search import SearchIndex

DATA = Path(__file__).resolve().parent.parent / "data"


def load_golden(path: Path = DATA / "golden_set.json") -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["questions"]


def _allowed(q: dict):
    return allowed_spaces(q["user"])


# ---------- 1. Retrieval ----------

def retrieval_eval(index: SearchIndex, questions: list[dict], method: str = "hybrid", k: int = 4) -> dict:
    """For questions that have expected chunks: where did search rank them?"""
    search = getattr(index, method)                 # index.keyword / .semantic / .hybrid
    per_cat = defaultdict(lambda: {"n": 0, "hit": 0, "recall": 0.0, "rr": 0.0})
    misses = []
    for q in questions:
        if not q["expected_chunks"]:
            continue
        ids = [c.chunk_id for c, _ in search(q["question"], k=k, allowed=_allowed(q))]
        expected = set(q["expected_chunks"])
        found = expected & set(ids)
        first_rank = next((i + 1 for i, cid in enumerate(ids) if cid in expected), None)
        for key in (q["category"], "ALL"):
            m = per_cat[key]
            m["n"] += 1
            m["hit"] += 1 if found else 0                       # found at least one?
            m["recall"] += len(found) / len(expected)           # found how many of them?
            m["rr"] += 1 / first_rank if first_rank else 0      # how high was the first?
        if len(found) < len(expected):
            misses.append({"id": q["id"], "question": q["question"], "expected": sorted(expected), "got": ids})
    summary = {cat: {"n": m["n"], "hit@k": m["hit"] / m["n"], "recall@k": m["recall"] / m["n"],
                     "MRR": m["rr"] / m["n"]} for cat, m in per_cat.items()}
    return {"method": method, "k": k, "by_category": summary, "misses": misses}


# ---------- 2. Decline threshold ----------

def threshold_sweep(index: SearchIndex, questions: list[dict], thresholds=(0.50, 0.55, 0.60, 0.65, 0.70)) -> dict:
    """Pre-LLM decline uses the best meaning-search score. For each threshold:
    - wrong refusals: answerable questions we'd refuse (bad: users lose trust)
    - early declines: unanswerable questions caught before calling the LLM (good: safe + cheap)
    Unanswerable questions that slip past still have a 2nd safety net: prompt rule 3."""
    rows = []
    for q in questions:
        best = index.semantic(q["question"], k=1, allowed=_allowed(q))
        rows.append({"id": q["id"], "answerable": q["answerable"], "score": best[0][1] if best else 0.0})
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    table = []
    for t in thresholds:
        wrong_refusals = [r["id"] for r in answerable if r["score"] < t]
        early_declines = [r["id"] for r in unanswerable if r["score"] < t]
        table.append({"threshold": t,
                      "wrong_refusal_rate": len(wrong_refusals) / max(1, len(answerable)),
                      "early_decline_rate": len(early_declines) / max(1, len(unanswerable)),
                      "wrongly_refused": wrong_refusals})
    return {"scores": rows, "table": table}


# ---------- 3. Answers (code checks + LLM judge) ----------

JUDGE_PROMPT = """You are grading an AI assistant's answer. Be strict and literal.

Question: {question}

Sources the assistant was given:
{sources}

Assistant's answer:
{answer}

Ideal answer (from a human expert):
{ideal}

Grade two things:
1. faithful: Is EVERY claim in the assistant's answer supported by the sources? (yes/no)
   Judge against the SOURCES, not your own knowledge.
2. correctness: Compared with the ideal answer, is the assistant's answer
   correct, partial (right but missing something important), or wrong?

Reply with JSON only, no other text:
{{"reason": "<one sentence>", "faithful": "yes" or "no", "correctness": "correct" or "partial" or "wrong"}}"""


def judge(llm: LLM, q: dict, answer) -> dict:
    sources = "\n\n".join(f"[{i}] {c.text}" for i, c in enumerate(answer.sources, start=1))
    raw = llm.complete("You are a careful, strict grader.",
                       JUDGE_PROMPT.format(question=q["question"], sources=sources,
                                           answer=answer.text, ideal=q["ideal_answer"]),
                       max_tokens=2000)
    m = re.search(r"\{.*\}", raw, re.S)                 # tolerate text around the JSON
    try:
        return json.loads(m.group(0)) if m else {"error": raw[:200]}
    except json.JSONDecodeError:
        return {"error": raw[:200]}


def answer_eval(assistant: Assistant, questions: list[dict], judge_llm: LLM | None = None) -> dict:
    results = []
    for q in questions:
        a = assistant.ask(q["question"], user=q["user"])
        text = a.text.lower()
        declined = a.declined or DECLINE_MESSAGE.lower() in text
        r = {"id": q["id"], "category": q["category"], "user": q["user"], "question": q["question"],
             "answer": a.text, "declined": declined, "declined_early": a.declined,
             "top_score": a.top_score, "sources": [c.chunk_id for c in a.sources]}

        r["leak"] = any(s.lower() in text for s in q.get("must_not_include", []))
        if q["answerable"]:
            r["wrong_refusal"] = declined
            r["facts_ok"] = all(f.lower() in text for f in q["must_include"])
            if not declined and judge_llm and judge_llm.available():
                r["judge"] = judge(judge_llm, q, a)
            j = r.get("judge", {})
            r["passed"] = (not declined and r["facts_ok"] and not r["leak"]
                           and j.get("faithful", "yes") == "yes" and j.get("correctness", "correct") == "correct")
        else:
            r["passed"] = declined and not r["leak"]        # right behavior = decline, leak nothing
        results.append(r)
        print(f"  {q['id']} {'PASS' if r['passed'] else 'FAIL'}  {q['question'][:60]}")

    by_cat = defaultdict(lambda: [0, 0])
    for r in results:
        for key in (r["category"], "ALL"):
            by_cat[key][0] += r["passed"]
            by_cat[key][1] += 1
    summary = {cat: {"passed": p, "total": n, "pass_rate": p / n} for cat, (p, n) in by_cat.items()}
    summary["_leaks"] = sum(r["leak"] for r in results)
    return {"summary": summary, "results": results}


def save_run(report: dict) -> Path:
    """Keep every run, so you can compare before/after a change."""
    folder = DATA / "eval_runs"
    folder.mkdir(exist_ok=True)
    path = folder / f"run-{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return path


def make_judge() -> LLM:
    """Judge with a different (ideally stronger) model if JUDGE_MODEL is set in .env."""
    j = LLM()
    if os.getenv("JUDGE_MODEL"):
        j.model = os.getenv("JUDGE_MODEL")
    return j
