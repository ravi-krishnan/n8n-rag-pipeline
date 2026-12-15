"""
Full evaluation harness — retrieval metrics (Precision@K, Recall@K, MRR, NDCG)
+ generation metrics (Faithfulness, Answer Relevance, Answer Correctness),
all computed locally. Appends one row per question + a summary row to a
running CSV so you can track scores across runs over time.

Requires test_questions.json using the expanded schema — see
test_questions_schema_example.json for the exact fields needed
(relevant_chunk_ids, optionally relevance_grades, gold_answer).

Usage:
    python run_eval_full.py --run-label "baseline_topk4"
"""
import argparse
import asyncio
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from retrieval_metrics import precision_at_k, recall_at_k, reciprocal_rank, ndcg_at_k
from passage_matching import match_retrieved_to_golden
from generation_metrics import faithfulness, answer_relevance, answer_correctness


async def call_backend(client: httpx.AsyncClient, backend_url: str, question: str) -> dict:
    start = time.monotonic()
    try:
        resp = await client.post(f"{backend_url}/ask", json={"question": question}, timeout=180)
        resp.raise_for_status()
        data = resp.json()

        # print(data)
        data["latency_sec"] = round(time.monotonic() - start, 2)
        data["error"] = None
    except Exception as e:
        print(f"[ERROR] Issue connecting to backend. Recieved \"{str(e)}\"")
        data = {"answer": "", "sources": [], "retrieved_chunk_ids": [],
                "latency_sec": round(time.monotonic() - start, 2), "error": str(e)}
    return data


async def evaluate_one(client: httpx.AsyncClient, item: dict, result: dict, args) -> dict:
    retrieved_chunks = result.get("retrieved_chunks", [])  # [{id, text, source}, ...] in rank order
    retrieved_texts = [c["text"] for c in retrieved_chunks]
    golden_passages = item.get("golden_passages", [])

    match = match_retrieved_to_golden(retrieved_texts, golden_passages, threshold=args.overlap_threshold)
    has_ground_truth = match["total_golden_passages"] > 0
    print("Test case has ground truth: ", has_ground_truth)

    metrics = {
        "precision_at_k": round(precision_at_k(match["relevance"]), 3) if has_ground_truth else "",
        "recall_at_k": (lambda v: round(v, 3) if v is not None else "")(
            recall_at_k(match["relevance"], match["total_golden_passages"])),
        "mrr": round(reciprocal_rank(match["relevance"]), 3) if has_ground_truth else "",
        "ndcg_at_k": (lambda v: round(v, 3) if v is not None else "")(ndcg_at_k(match["relevance_grades"])),
    }

    if result.get("answer") and not result.get("error"):
        context_text = "\n\n".join(retrieved_texts)  # the REAL retrieved text, not a filename stand-in
        faith = await faithfulness(client, args.ollama, args.judge_model, result["answer"], context_text)
        relev = await answer_relevance(client, args.ollama, args.judge_model, item["question"], result["answer"])
        corr = await answer_correctness(client, args.ollama, args.judge_model, result["answer"], item.get("gold_answer"))
        metrics["faithfulness"] = round(faith, 3) if faith is not None else ""
        metrics["answer_relevance"] = round(relev, 3) if relev is not None else ""
        metrics["answer_correctness"] = round(corr, 3) if corr is not None else ""
    else:
        metrics["faithfulness"] = metrics["answer_relevance"] = metrics["answer_correctness"] = ""

    return metrics


async def main_async(args):
    print(f"Reading the \"{args.test_file}\" for test questions..")
    items = json.loads(Path(args.test_file).read_text(encoding="utf-8"))
    log_path = Path(args.log_file)
    print(f"Appendung to \"{args.test_file}\" log..")
    log_exists = log_path.exists()
    run_timestamp = datetime.now(timezone.utc).isoformat()

    fieldnames = ["run_label", "timestamp", "id", "question", "type", "answerable",
                  "answer", "latency_sec", "error",
                  "precision_at_k", "recall_at_k", "mrr", "ndcg_at_k",
                  "faithfulness", "answer_relevance", "answer_correctness"]

    rows = []
    async with httpx.AsyncClient() as client:
        for item in items:
            result = await call_backend(client, args.backend, item["question"])
            print(f"{result['answer']}")

            ## Check
            for _ in range(result['chunks_used']):
                print(f"{_+1}. {result['retrieved_chunks'][_]['id']}")

            metrics = await evaluate_one(client, item, result, args)
            row = {
                "run_label": args.run_label, "timestamp": run_timestamp,
                "id": item["id"], "question": item["question"], "type": item["type"],
                "answerable": item["answerable"], "answer": result.get("answer", ""),
                "latency_sec": result.get("latency_sec", ""), "error": result.get("error") or "",
                **metrics,
            }
            rows.append(row)
            print(f"[{item['id']}] P={metrics['precision_at_k']!s:>6} R={metrics['recall_at_k']!s:>6} "
                  f"MRR={metrics['mrr']!s:>6} NDCG={metrics['ndcg_at_k']!s:>6} "
                  f"Faith={metrics['faithfulness']!s:>6} Rel={metrics['answer_relevance']!s:>6} "
                  f"Corr={metrics['answer_correctness']!s:>6}")

    def avg(col):
        vals = [r[col] for r in rows if r[col] != ""]
        return round(sum(vals) / len(vals), 3) if vals else ""

    summary = {"run_label": args.run_label, "timestamp": run_timestamp, "id": "SUMMARY",
               "question": "", "type": "", "answerable": "", "answer": "",
               "latency_sec": avg("latency_sec"), "error": "",
               "precision_at_k": avg("precision_at_k"), "recall_at_k": avg("recall_at_k"),
               "mrr": avg("mrr"), "ndcg_at_k": avg("ndcg_at_k"),
               "faithfulness": avg("faithfulness"), "answer_relevance": avg("answer_relevance"),
               "answer_correctness": avg("answer_correctness")}
    rows.append(summary)

    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not log_exists:
            writer.writeheader()
        writer.writerows(rows)

    print(f"\nRun '{args.run_label}' logged to {log_path}")
    for k in ["precision_at_k", "recall_at_k", "mrr", "ndcg_at_k", "faithfulness", "answer_relevance", "answer_correctness"]:
        print(f"  avg {k}: {summary[k]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-label", required=True)
    ap.add_argument("--test-file", default="./test case/test_questions.json")
    ap.add_argument("--log-file", default="eval_log_full.csv")
    ap.add_argument("--backend", default="http://localhost:8000")
    ap.add_argument("--ollama", default="http://localhost:11434")
    ap.add_argument("--judge-model", default="llama3.2:3b", help="Local model used as the judge")
    ap.add_argument("--overlap-threshold", type=float, required=True,
                    help="Fraction of a golden passage that must appear in a chunk to count as relevant")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()