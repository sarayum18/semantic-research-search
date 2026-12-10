import re

import numpy as np
from rank_bm25 import BM25Okapi

from src.data_loader import load_dataset


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


class BM25Search:

    def __init__(self, corpus):
        self.corpus = corpus
        self.document_ids = list(corpus.keys())

        documents = [
            corpus[doc_id]["title"] + " " +
            corpus[doc_id]["text"]
            for doc_id in self.document_ids
        ]

        tokenized_documents = [
            tokenize(document)
            for document in documents
        ]

        self.bm25 = BM25Okapi(
            tokenized_documents,
            k1=1.5,
            b=0.75
        )

    def search(self, query, top_k=10):
        tokenized_query = tokenize(query)

        if not tokenized_query or top_k <= 0:
            return []

        scores = self.bm25.get_scores(tokenized_query)

        ranked_indices = np.argsort(
            -scores,
            kind="stable"
        )[:top_k]

        results = []

        for index in ranked_indices:
            document_id = self.document_ids[index]

            results.append({
                "doc_id": document_id,
                "title": self.corpus[document_id]["title"],
                "abstract": self.corpus[document_id]["text"],
                "score": float(scores[index])
            })

        return results


if __name__ == "__main__":
    corpus, queries, qrels = load_dataset()

    search_engine = BM25Search(corpus)

    query = "Effects of exercise on cardiovascular health"

    results = search_engine.search(query, top_k=5)

    print("\nQuery:", query)

    for rank, result in enumerate(results, start=1):
        print(f"\nRank {rank}")
        print("Title:", result["title"])
        print("Score:", round(result["score"], 4))