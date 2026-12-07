"""Step 6: run the evals.

    python step6_evals.py              # Parts 1-2: retrieval + decline threshold (free, no LLM)
    python step6_evals.py --answers    # also Part 3: full answers + LLM judge (~50 LLM calls)
"""
import sys

from assistant.answer import Assistant
from assistant.chunking import chunk_all
from assistant.documents import load_documents
from assistant.evals import (answer_eval, load_golden, make_judge, retrieval_eval,
                             save_run, threshold_sweep)
from assistant.search import SearchIndex

questions = load_golden()
index = SearchIndex(chunk_all(load_documents()))
print(f"Golden set: {len(questions)} questions.  Embeddings: {index.embedder.name}  Re-ranker: {index.reranker.name}\n")
report = {}

# ---------- Part 1: retrieval, comparing the three search methods ----------
print("=" * 78)
print("PART 1  Retrieval: did search find the right chunk in the top 4?")
print("=" * 78)
cats = ["lookup", "paraphrase", "exception", "multi_part", "exact_code", "permission", "ALL"]
print(f"{'method':10}" + "".join(f"{c[:10]:>11}" for c in cats) + "   (recall@4)")
report["retrieval"] = {}
for method in ("keyword", "semantic", "hybrid", "hybrid_rerank"):
    r = retrieval_eval(index, questions, method)
    report["retrieval"][method] = r
    row = "".join(f"{r['by_category'].get(c, {}).get('recall@k', float('nan')):>11.2f}" for c in cats)
    print(f"{method[:13]:13}{row[3:]}")
print("\nMRR (how high the right chunk ranks, 1.0 = always first):",
      "  ".join(f"{m}={report['retrieval'][m]['by_category']['ALL']['MRR']:.2f}" for m in report["retrieval"]))
hy = report["retrieval"]["hybrid_rerank"]
for m in hy["misses"]:
    print(f"  hybrid_rerank missed {m['id']}: \"{m['question']}\"\n      expected {m['expected']}\n      got      {m['got']}")

# ---------- Part 2: decline threshold ----------
print("\n" + "=" * 78)
print("PART 2  Decline threshold: refuse junk without refusing good questions")
print("=" * 78)
sweep = threshold_sweep(index, questions)
report["threshold"] = sweep
print("Best-match score per question (A = answerable, X = should decline):")
for row in sorted(sweep["scores"], key=lambda r: r["score"]):
    print(f"  {row['score']:.3f}  {'A' if row['answerable'] else 'X'}  {row['id']}")
print(f"\n{'threshold':>10} {'wrong refusals':>16} {'early declines':>16}   refused by mistake")
for t in sweep["table"]:
    print(f"{t['threshold']:>10.2f} {t['wrong_refusal_rate']:>15.0%} {t['early_decline_rate']:>16.0%}   {', '.join(t['wrongly_refused']) or '-'}")
print("Wrong refusals should be ~0%. Early declines: higher is better (safer, cheaper).")

# ---------- Part 3: answers ----------
if "--answers" in sys.argv:
    print("\n" + "=" * 78)
    print("PART 3  Answers: code checks + LLM judge")
    print("=" * 78)
    assistant = Assistant(index)
    judge_llm = make_judge()
    print(f"Assistant: {assistant.llm.describe()}   Judge: {judge_llm.describe()}\n")
    ans = answer_eval(assistant, questions, judge_llm)
    report["answers"] = ans
    print(f"\n{'category':14} {'passed':>8}")
    for cat in cats[:-1] + ["unanswerable", "ALL"]:
        s = ans["summary"].get(cat)
        if s:
            print(f"{cat:14} {s['passed']:>3}/{s['total']:<3} {s['pass_rate']:>5.0%}")
    print(f"\nPermission leaks: {ans['summary']['_leaks']}   (must be 0)")
    print("\nFailures, and why:")
    for r in ans["results"]:
        if not r["passed"]:
            why = []
            if r.get("wrong_refusal"): why.append("refused an answerable question")
            if r.get("facts_ok") is False: why.append("missing a required fact")
            if r["leak"]: why.append("LEAKED restricted text")
            j = r.get("judge", {})
            if j.get("faithful") == "no": why.append("judge: not faithful to sources")
            if j.get("correctness") in ("partial", "wrong"): why.append(f"judge: {j['correctness']}")
            if not why and not r["declined"]: why.append("should have declined")
            print(f"  {r['id']} [{r['category']}] {'; '.join(why)}")
            print(f"      A: {r['answer'][:160]}")
            if j.get("reason"): print(f"      judge: {j['reason']}")
else:
    print("\nRun with --answers to also grade the final answers (uses the LLM).")

print(f"\nSaved this run to {save_run(report)}")
