from src.data_loader import load_dataset
from src.bm25_search import BM25Search
from src.semantic_search import SemanticSearch
from src.hybrid_search import HybridSearch


class SearchEngine:

    def __init__(self):
        self.corpus, self.queries, self.qrels = load_dataset()

        self.bm25 = BM25Search(self.corpus)
        self.semantic = SemanticSearch(self.corpus)

        self.hybrid = HybridSearch(
            self.corpus,
            self.bm25,
            self.semantic
        )

    def search(self, query, method="hybrid", top_k=10):

        method = method.lower()

        if method == "bm25":
            return self.bm25.search(query, top_k)

        elif method == "semantic":
            return self.semantic.search(query, top_k)

        elif method == "hybrid":
            return self.hybrid.search(query, top_k)

        else:
            raise ValueError("Invalid retrieval method")

    def compare(self, query, top_k=10):
        candidate_k = max(
            self.hybrid.candidate_k,
            top_k
        )

        bm25_results = self.bm25.search(
            query,
            candidate_k
        )

        semantic_results = self.semantic.search(
            query,
            candidate_k
        )

        hybrid_results = self.hybrid.fuse(
            bm25_results,
            semantic_results,
            top_k
        )

        return {
            "BM25": bm25_results[:top_k],
            "Semantic": semantic_results[:top_k],
            "Hybrid": hybrid_results
        }


if __name__ == "__main__":
    engine = SearchEngine()

    query = input("Enter a search query: ").strip()

    if query:
        results = engine.compare(query, top_k=5)

        for method, papers in results.items():
            print(f"\n--- {method} ---")

            for rank, paper in enumerate(papers, start=1):
                print(
                    f"{rank}. {paper['title']} "
                    f"({paper['score']:.4f})"
                )