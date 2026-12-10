import json
import csv
import zipfile
from pathlib import Path

import requests


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DATASET_DIR = DATA_DIR / "scifact"

DATASET_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/"
    "thakur/BEIR/datasets/scifact.zip"
)


def download_dataset():
    required_files = [
        DATASET_DIR / "corpus.jsonl",
        DATASET_DIR / "queries.jsonl",
        DATASET_DIR / "qrels" / "test.tsv",
    ]

    if all(path.exists() for path in required_files):
        print("Dataset already downloaded.")
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR / "scifact.zip"

    print("Downloading SciFact dataset...")

    response = requests.get(DATASET_URL, timeout=120)
    response.raise_for_status()

    zip_path.write_bytes(response.content)

    print("Extracting dataset...")

    with zipfile.ZipFile(zip_path, "r") as zip_file:
        zip_file.extractall(DATA_DIR)

    zip_path.unlink()

    print("Dataset downloaded successfully.")


def load_corpus():
    corpus = {}

    with open(
        DATASET_DIR / "corpus.jsonl",
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:
            document = json.loads(line)

            corpus[str(document["_id"])] = {
                "title": document.get("title", ""),
                "text": document.get("text", "")
            }

    return corpus


def load_queries():
    queries = {}

    with open(
        DATASET_DIR / "queries.jsonl",
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:
            query = json.loads(line)
            queries[str(query["_id"])] = query["text"]

    return queries


def load_qrels(split="test"):
    qrels = {}

    file_path = DATASET_DIR / "qrels" / f"{split}.tsv"

    with open(file_path, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file, delimiter="\t")

        for row in reader:
            query_id = str(row["query-id"])
            document_id = str(row["corpus-id"])
            score = int(row["score"])

            if query_id not in qrels:
                qrels[query_id] = {}

            qrels[query_id][document_id] = score

    return qrels


def load_dataset(split="test"):
    download_dataset()

    corpus = load_corpus()
    all_queries = load_queries()
    qrels = load_qrels(split)

    queries = {
        query_id: all_queries[query_id]
        for query_id in qrels
    }

    return corpus, queries, qrels


if __name__ == "__main__":
    corpus, queries, qrels = load_dataset()

    print("\nDataset statistics")
    print("Number of papers:", len(corpus))
    print("Number of queries:", len(queries))
    print("Queries with judgments:", len(qrels))

    paper_id = next(iter(corpus))

    print("\nExample paper:")
    print("ID:", paper_id)
    print("Title:", corpus[paper_id]["title"])
    print("Abstract:", corpus[paper_id]["text"])

    query_id = next(iter(queries))

    print("\nExample query:")
    print(queries[query_id])

    print("\nRelevant papers:")
    print(qrels[query_id])