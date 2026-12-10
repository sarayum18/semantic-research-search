from collections import defaultdict

from src.data_loader import load_dataset
from src.bm25_search import BM25Search
from src.semantic_search import SemanticSearch


class HybridSearch:

    def __init__(
        self,
        corpus,
        bm25_search,
        semantic_search,
        rrf_k=60,
        candidate_k=100
    ):
        self.corpus = corpus
        self.bm25_search = bm25_search
        self.semantic_search = semantic_search

        self.rrf_k = rrf_k
        self.candidate_k = candidate_k

    def fuse(self, bm25_results, semantic_results, top_k=10):
        if top_k <= 0:
            return []

        scores = defaultdict(float)

        for rank, result in enumerate(bm25_results, start=1):
            document_id = result["doc_id"]

            scores[document_id] += (
                1 / (self.rrf_k + rank)
            )

        for rank, result in enumerate(
            semantic_results,
            start=1
        ):
            document_id = result["doc_id"]

            scores[document_id] += (
                1 / (self.rrf_k + rank)
            )

        ranked_documents = sorted(
            scores.items(),
            key=lambda item: (-item[1], item[0])
        )[:top_k]

        results = []

        for document_id, score in ranked_documents:

            results.append({
                "doc_id": document_id,
                "title": self.corpus[document_id]["title"],
                "abstract": self.corpus[document_id]["text"],
                "score": float(score)
            })

        return results

    def search(self, query, top_k=10):
        if not query.strip() or top_k <= 0:
            return []

        candidate_k = max(self.candidate_k, top_k)

        bm25_results = self.bm25_search.search(
            query,
            top_k=candidate_k
        )

        semantic_results = self.semantic_search.search(
            query,
            top_k=candidate_k
        )

        return self.fuse(
            bm25_results,
            semantic_results,
            top_k=top_k
        )


if __name__ == "__main__":
    corpus, queries, qrels = load_dataset()

    bm25 = BM25Search(corpus)
    semantic = SemanticSearch(corpus)

    hybrid = HybridSearch(
        corpus,
        bm25,
        semantic
    )

    query = "Effects of exercise on cardiovascular health"

    results = hybrid.search(query, top_k=5)

    print("\nQuery:", query)

    for rank, result in enumerate(results, start=1):
        print(f"\nRank {rank}")
        print("Title:", result["title"])
        print("Hybrid score:", round(result["score"], 6))