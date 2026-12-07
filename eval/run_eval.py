"""Evaluation.

python -m eval.run_eval              retrieval metrics only (no API calls)
python -m eval.run_eval --generate   also answers the questions marked "llm" (about 13 Gemini calls)
"""
import argparse
import json
import re
import sys
from pathlib import Path

from rag import config
from rag.generate import answer
from rag.retrieve import Retriever

HERE = Path(__file__).resolve().parent


def gold_rank(hits, gold):
    """1-based rank of the first chunk containing a gold paragraph, else None."""
    for rank, (chunk, _) in enumerate(hits, 1):
        if set(chunk["paras"]) & set(gold):
            return rank
    return None


def retrieval_eval(retriever, questions):
    answerable = [q for q in questions if q["gold"]]
    print(f"\nRETRIEVAL ({len(answerable)} answerable questions)")
    print(f"{'mode':<15}{'hit@1':>8}{'hit@3':>8}{'hit@6':>8}{'MRR':>8}")
    report = {}
    for mode in ("dense", "bm25", "hybrid", "hybrid_rerank"):
        ranks = [gold_rank(retriever.search(q["q"], mode=mode), q["gold"]) for q in answerable]
        row = {f"hit@{k}": sum(bool(r and r <= k) for r in ranks) / len(ranks) for k in (1, 3, 6)}
        row["mrr"] = sum(1 / r for r in ranks if r) / len(ranks)
        row["missed"] = [q["id"] for q, r in zip(answerable, ranks) if not r]
        report[mode] = row
        print(f"{mode:<15}{row['hit@1']:>8.2f}{row['hit@3']:>8.2f}{row['hit@6']:>8.2f}{row['mrr']:>8.2f}"
              f"   missed: {', '.join(row['missed']) or '-'}")
    return report


def generation_eval(retriever, questions):
    rows = []
    print("\nANSWERS")
    for q in (q for q in questions if q.get("llm")):
        try:
            result = answer(q["q"], retriever.search(q["q"]))
        except RuntimeError as error:  # usually the free-tier quota
            print(f"stopped at {q['id']}: {error}")
            break
        row = {"id": q["id"], "type": q["type"], "answered": result["answerable"], "answer": result["answer"]}
        if q["gold"]:
            row["facts_ok"] = result["answerable"] and all(
                re.search(f, result["answer"], re.I) for f in q["facts"])
            row["citation_ok"] = any(set(c["paras"]) & set(q["gold"]) for _, c in result["sources"])
            row["passed"] = row["facts_ok"] and row["citation_ok"]
        else:
            row["passed"] = not result["answerable"]
        rows.append(row)
        print(f"{q['id']} {q['type']:<24}{'PASS' if row['passed'] else 'FAIL'}")

    def rate(items, key):
        return f"{sum(r[key] for r in items)}/{len(items)}" if items else "n/a"

    yes = [r for r in rows if "facts_ok" in r]
    no = [r for r in rows if "facts_ok" not in r]
    summary = {"correct_facts": rate(yes, "facts_ok"), "correct_citation": rate(yes, "citation_ok"),
               "correct_refusal": rate(no, "passed"),
               "wrong_refusal": f"{sum(not r['answered'] for r in yes)}/{len(yes)}"}
    print(summary)
    return {"model": config.LLM_MODEL, "summary": summary, "rows": rows}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    lines = (HERE / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    questions = [json.loads(l) for l in lines if l.strip()]
    retriever = Retriever()
    report = {"retrieval": retrieval_eval(retriever, questions)}
    if args.generate:
        report["generation"] = generation_eval(retriever, questions)
    name = "results_full.json" if args.generate else "results_retrieval.json"
    (HERE / name).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved eval/{name}")


if __name__ == "__main__":
    main()
