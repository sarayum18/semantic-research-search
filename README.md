# Semantic Search for Research Papers

## Project Overview

Finding relevant research papers can be difficult when users describe concepts using different terminology from the papers themselves. Traditional keyword-based retrieval methods may overlook relevant documents that discuss similar concepts using different words.

This project implements and compares three information retrieval methods:

- BM25 keyword-based retrieval
- Embedding-based semantic retrieval
- Hybrid retrieval using Reciprocal Rank Fusion

The system provides an interactive web application that allows users to search scientific literature, compare ranked results, inspect paper abstracts, and examine retrieval performance.

## Team Members

- Sarayu Manne — Project Coordinator
- Medha Mamidipaka

## Dataset

We use the SciFact dataset from the BEIR benchmark. The dataset contains 5,183 scientific research papers and 300 test queries with relevance judgments.

Each research paper contains a unique document ID, title, and abstract. The relevance judgments identify papers considered relevant to individual evaluation queries.

The dataset is automatically downloaded when the application is first executed.

## Technologies

- Python 3.11
- Rank-BM25
- Sentence Transformers
- NumPy
- Pandas
- Matplotlib
- Streamlit

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/semantic-research-search.git
cd semantic-research-search
```

Create a Python environment:

```bash
conda create -n research-search python=3.11 -y
conda activate research-search
```

Install dependencies:

```bash
pip install -r requirements.txt
```

An internet connection is required during the first execution to download the dataset and pretrained embedding model.

## Running the Application

Launch the application:

```bash
streamlit run app.py
```

Open http://localhost:8501 in a web browser.

During the first execution, the application downloads the dataset, loads the pretrained embedding model, and generates embeddings for all research papers. The embeddings are saved locally for subsequent executions.

## How to Use the Application

1. Enter a research query in the search bar.
2. Select BM25, Semantic, Hybrid, or Compare All from the sidebar.
3. Choose the number of results to display.
4. Click Search.
5. Expand individual results to view their abstracts.
6. Navigate to the Evaluation Results tab to compare retrieval performance.

Example queries:

- Effects of sleep on memory
- Cancer treatment using immunotherapy
- Exercise and cardiovascular health

## System Implementation

### Dataset Preparation

The data loader downloads and extracts the SciFact dataset. Research paper titles and abstracts are stored in a dictionary indexed by document ID. Evaluation queries and relevance judgments are loaded separately.

### BM25 Retrieval

The BM25 implementation combines each paper's title and abstract and tokenizes the resulting text. The Rank-BM25 library constructs an index and calculates relevance scores based on query term frequency, inverse document frequency, and document length.

Documents are ranked in descending order of their BM25 scores.

### Semantic Retrieval

Semantic retrieval uses the pretrained all-MiniLM-L6-v2 Sentence Transformer model to generate 384-dimensional embeddings for research papers and user queries.

Document embeddings are normalized and cached locally. Query embeddings are compared against the stored document embeddings using cosine similarity, implemented as a dot product between normalized vectors.

Documents with the highest similarity scores are returned.

### Hybrid Retrieval

Hybrid retrieval combines the BM25 and semantic rankings using Reciprocal Rank Fusion.

Each method retrieves up to 100 candidate documents. Documents receive a contribution based on their rank in each retrieval method, using an RRF constant of 60. Contributions are summed, and documents are ranked according to their combined scores.

This approach avoids directly combining BM25 and cosine similarity scores, which use different numerical scales.

### User Interface

The user interface is implemented using Streamlit. It supports individual retrieval methods, side-by-side result comparison, expandable abstracts, adjustable result counts, and visualization of evaluation metrics.

## Evaluation

The retrieval methods are evaluated using the 300 SciFact test queries and their associated relevance judgments.

Run the full evaluation:

```bash
python -m src.evaluate
```

To evaluate a smaller subset:

```bash
python -m src.evaluate --limit 10
```

The following metrics are used:

- **Precision@10:** Measures the proportion of relevant papers among the top ten retrieved results.
- **NDCG@10:** Measures ranking quality while assigning greater importance to relevant documents appearing higher in the results.

### Results

| Retrieval Method | Precision@10 | NDCG@10 |
|---|---:|---:|
| BM25 | TBD | TBD |
| Semantic | TBD | TBD |
| Hybrid | TBD | TBD |

Replace these values with the results generated by the evaluation script.

Detailed per-query results, retrieved document rankings, and performance visualizations are available in the `results/` directory.

### Results Analysis

Add a discussion of the actual evaluation results, including which retrieval method performed best overall, examples of queries where each method performed well, and possible explanations for performance differences.

## Project Structure

```text
semantic-research-search/
├── data/
├── indexes/
├── results/
├── src/
│   ├── data_loader.py
│   ├── bm25_search.py
│   ├── semantic_search.py
│   ├── hybrid_search.py
│   ├── search_engine.py
│   └── evaluate.py
├── app.py
├── requirements.txt
└── README.md
```

The `data/` and `indexes/` directories are generated automatically and are not included in the GitHub repository.

## Limitations

The SciFact dataset focuses on scientific literature, and its evaluation queries are scientific claims rather than conventional search questions. Consequently, evaluation results may not generalize to every type of research query.

The pretrained embedding model may truncate longer abstracts. Additionally, relevance judgments may not include every potentially relevant research paper.

The current implementation performs retrieval locally and is intended for relatively small research paper collections.

## Future Work

Potential improvements include evaluating additional embedding models, experimenting with weighted hybrid retrieval, supporting larger research paper collections, and incorporating publication metadata and filtering capabilities.

## References

- BEIR Benchmark: https://github.com/beir-cellar/beir
- SciFact: https://github.com/allenai/scifact
- Sentence Transformers: https://www.sbert.net/
- Rank-BM25: https://github.com/dorianbrown/rank_bm25
- Streamlit: https://streamlit.io/

## Application Screenshots

### Search Interface

![Search Interface]

### Retrieval Comparison

![Retrieval Comparison]

### Evaluation Results

![Evaluation Results]