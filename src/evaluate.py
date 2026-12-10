import math
import argparse
import time
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from src.search_engine import SearchEngine


ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results"


def precision_at_k(results, relevance, k=10):

    relevant_count = sum(
        1
        for result in results[:k]
        if relevance.get(result["doc_id"], 0) > 0
    )

    return relevant_count / k


def dcg_at_k(relevance_scores, k=10):

    dcg = 0.0

    for index, relevance in enumerate(
        relevance_scores[:k],
        start=1
    ):
        dcg += (
            (2 ** relevance - 1) /
            math.log2(index + 1)
        )

    return dcg


def ndcg_at_k(results, relevance, k=10):

    retrieved_relevance = [
        relevance.get(result["doc_id"], 0)
        for result in results[:k]
    ]

    ideal_relevance = sorted(
        relevance.values(),
        reverse=True
    )

    dcg = dcg_at_k(retrieved_relevance, k)
    idcg = dcg_at_k(ideal_relevance, k)

    if idcg == 0:
        return 0.0

    return dcg / idcg


def evaluate(limit=None):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    engine = SearchEngine()

    query_items = list(engine.queries.items())

    if limit is not None:
        query_items = query_items[:limit]

    rows = []
    ranking_rows = []

    start_time = time.perf_counter()

    total_queries = len(query_items)

    for index, (query_id, query) in enumerate(
        query_items,
        start=1
    ):
        relevance = engine.qrels[query_id]

        all_results = engine.compare(query, top_k=10)

        for method, results in all_results.items():

            precision = precision_at_k(
                results,
                relevance,
                k=10
            )

            ndcg = ndcg_at_k(
                results,
                relevance,
                k=10
            )

            rows.append({
                "query_id": query_id,
                "query": query,
                "method": method,
                "precision_at_10": precision,
                "ndcg_at_10": ndcg
            })

            for rank, result in enumerate(results, start=1):

                ranking_rows.append({
                    "query_id": query_id,
                    "query": query,
                    "method": method,
                    "rank": rank,
                    "doc_id": result["doc_id"],
                    "title": result["title"],
                    "score": result["score"],
                    "relevance": relevance.get(
                        result["doc_id"],
                        0
                    )
                })

        if index % 10 == 0 or index == total_queries:
            print(
                f"Evaluated {index}/{total_queries} queries"
            )

    details = pd.DataFrame(rows)

    summary = (
        details.groupby("method", sort=False)
        [["precision_at_10", "ndcg_at_10"]]
        .mean()
        .reset_index()
    )

    rankings = pd.DataFrame(ranking_rows)

    suffix = "" if limit is None else f"_sample_{limit}"

    details.to_csv(
        RESULTS_DIR / f"per_query_results{suffix}.csv",
        index=False
    )

    summary.to_csv(
        RESULTS_DIR / f"evaluation{suffix}.csv",
        index=False
    )

    rankings.to_csv(
        RESULTS_DIR / f"rankings{suffix}.csv",
        index=False
    )

    ax = summary.set_index("method")[
        ["precision_at_10", "ndcg_at_10"]
    ].plot(
        kind="bar",
        figsize=(9, 5),
        rot=0
    )

    ax.set_title("Retrieval Performance Comparison")
    ax.set_xlabel("Retrieval Method")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)

    ax.legend(["Precision@10", "NDCG@10"])

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / f"comparison{suffix}.png",
        dpi=200
    )

    plt.close()

    elapsed = time.perf_counter() - start_time

    print("\nFinal Evaluation Results")
    print(summary.to_string(index=False))

    print(f"\nEvaluated {total_queries} queries.")
    print(f"Evaluation time: {elapsed:.2f} seconds")
    print("Results saved to:", RESULTS_DIR)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N queries"
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    evaluate(limit=args.limit)