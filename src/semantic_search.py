
import hashlib
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from src.data_loader import load_dataset


ROOT_DIR = Path(__file__).resolve().parents[1]
INDEX_DIR = ROOT_DIR / "indexes"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class SemanticSearch:

    def __init__(self, corpus):
        self.corpus = corpus
        self.document_ids = list(corpus.keys())

        print("Loading embedding model...")

        self.model = SentenceTransformer(MODEL_NAME)

        self.embeddings = self.load_or_create_embeddings()

    def load_or_create_embeddings(self):
        INDEX_DIR.mkdir(parents=True, exist_ok=True)

        embeddings_path = INDEX_DIR / "embeddings.npy"
        metadata_path = INDEX_DIR / "metadata.json"

        documents = [
            self.corpus[doc_id]["title"] + " " +
            self.corpus[doc_id]["text"]
            for doc_id in self.document_ids
        ]

        fingerprint = hashlib.sha256(
            json.dumps(
                list(zip(self.document_ids, documents)),
                ensure_ascii=False
            ).encode("utf-8")
        ).hexdigest()

        expected_metadata = {
            "model": MODEL_NAME,
            "fingerprint": fingerprint
        }

        if embeddings_path.exists() and metadata_path.exists():

            with open(metadata_path, "r") as file:
                saved_metadata = json.load(file)

            if saved_metadata == expected_metadata:
                embeddings = np.load(embeddings_path)

                if embeddings.shape == (
                    len(self.document_ids),
                    self.model.get_sentence_embedding_dimension()
                ):
                    print("Loading saved embeddings...")
                    return embeddings

        print("Generating paper embeddings...")

        embeddings = self.model.encode(
            documents,
            batch_size=32,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        np.save(embeddings_path, embeddings)

        with open(metadata_path, "w") as file:
            json.dump(expected_metadata, file)

        print("Embeddings saved successfully.")

        return embeddings

    def search(self, query, top_k=10):
        if not query.strip() or top_k <= 0:
            return []

        query_embedding = self.model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        scores = self.embeddings @ query_embedding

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

    search_engine = SemanticSearch(corpus)

    query = "Effects of exercise on cardiovascular health"

    results = search_engine.search(query, top_k=5)

    print("\nQuery:", query)

    for rank, result in enumerate(results, start=1):
        print(f"\nRank {rank}")
        print("Title:", result["title"])
        print("Similarity:", round(result["score"], 4))