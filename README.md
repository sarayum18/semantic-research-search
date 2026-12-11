# Semantic Search for Research Papers

## Project Overview

Finding relevant research papers can be difficult when users describe concepts using different terminology from the papers themselves. Traditional keyword-based search may overlook papers that discuss similar concepts using different words.

Our project compares three retrieval methods to determine whether semantic similarity can improve research paper search:

- BM25 keyword-based retrieval
- Embedding-based semantic retrieval
- Hybrid retrieval using Reciprocal Rank Fusion (RRF)

We also developed an interactive web application that allows users to search research papers, compare retrieval methods, view abstracts, and explore evaluation results.

## Team Members

- Sarayu Manne (smann29) — Project Coordinator
- Medha Mamidipaka (mmami)

## Dataset

We use the SciFact dataset from the BEIR benchmark, which contains 5,183 scientific research papers and 300 test queries with relevance judgments.

Each paper contains a document ID, title, and abstract. The relevance judgments identify which papers are relevant to each evaluation query.

The dataset is automatically downloaded if it is not already available locally.

## Technologies

- Python
- Rank-BM25
- Sentence Transformers
- NumPy
- Pandas
- Matplotlib
- Streamlit

## Installation

Clone the repository:

```bash
git clone https://github.com/sarayum18/semantic-research-search.git
cd semantic-research-search
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

An internet connection is required during the first execution to download the dataset and pretrained embedding model.

## Running the Application

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in a web browser.

During the first execution, the system generates document embeddings and saves them locally for future use.

## How to Use

1. Enter a research query.
2. Select BM25, Semantic, Hybrid, or Compare All.
3. Choose the number of results to display.
4. Click Search.
5. Expand individual results to read their abstracts.
6. Open the Evaluation Results tab to compare retrieval performance.

Example queries:

- Effects of sleep on memory
- Cancer treatment using immunotherapy
- Exercise and cardiovascular health
- Relationship between diet and diabetes

## System Implementation

### Dataset Preparation

The data loader downloads and extracts the SciFact dataset. Research papers are stored in a dictionary indexed by document ID. Evaluation queries and relevance judgments are loaded separately.

### BM25 Retrieval

BM25 serves as our keyword-based baseline. Each paper's title and abstract are combined, converted to lowercase, and tokenized.

We use BM25Okapi with k1 = 1.5 and b = 0.75. Papers are ranked based on term frequency, inverse document frequency, and document length.

### Semantic Retrieval

Semantic search uses the pretrained all-MiniLM-L6-v2 Sentence Transformer model to generate 384-dimensional embeddings for research papers and queries.

Document embeddings are generated in batches of 32, normalized, and cached locally. Cosine similarity is calculated using the dot product between normalized query and document embeddings.

This allows the system to retrieve papers that discuss similar concepts even when they use different terminology.

### Hybrid Retrieval

Hybrid search combines BM25 and semantic rankings using Reciprocal Rank Fusion.

Each method retrieves 100 candidate documents during evaluation. Documents receive a score based on their ranking positions using an RRF constant of 60.

The contributions from both methods are added together:

RRF(d) = sum(1 / (60 + rank(d)))

This avoids directly combining BM25 and cosine similarity scores, which use different numerical scales.

### User Interface

The Streamlit application supports individual retrieval methods, side-by-side comparisons, adjustable result counts, expandable abstracts, and evaluation visualizations.

The search engine is cached to avoid unnecessary initialization during user interactions.

## Evaluation

All three retrieval methods are evaluated using the same 300 SciFact test queries and relevance judgments.

Run the full evaluation:

```bash
python -m src.evaluate
```

To evaluate a smaller subset:

```bash
python -m src.evaluate --limit 10
```

### Evaluation Metrics

- **Precision@10:** The proportion of relevant papers among the top ten retrieved results.
- **NDCG@10:** Measures ranking quality by giving more importance to relevant papers appearing near the top.

Both metrics are averaged across all evaluation queries.

### Experimental Configuration

| Parameter | Value |
|---|---|
| Research papers | 5,183 |
| Evaluation queries | 300 |
| BM25 k1 | 1.5 |
| BM25 b | 0.75 |
| Embedding model | all-MiniLM-L6-v2 |
| Embedding dimensions | 384 |
| Embedding batch size | 32 |
| RRF constant | 60 |
| Candidates per method | 100 |
| Evaluation cutoff | 10 |

### Results

| Retrieval Method | Precision@10 | NDCG@10 |
|---|---:|---:|
| BM25 | 0.085000 | 0.651893 |
| Semantic | 0.088333 | 0.645082 |
| Hybrid | **0.090000** | **0.681647** |

All 300 queries were evaluated in 16.14 seconds during our recorded run, excluding search engine initialization.

![Retrieval Performance](results/comparison.png)

### Results Analysis

Hybrid retrieval performed best on both evaluation metrics. Compared to BM25, hybrid retrieval improved Precision@10 by 5.88% and NDCG@10 by 4.56%.

Semantic retrieval achieved slightly higher precision than BM25 but lower NDCG. This suggests that semantic search retrieved more judged-relevant papers on average, while BM25 achieved better normalized ranking quality.

By combining both methods, hybrid retrieval benefits from keyword matching and semantic similarity. These results support our original hypothesis that combining the two approaches can improve research paper retrieval.

Precision scores are relatively low because SciFact queries can have fewer than ten judged-relevant papers. NDCG provides additional insight into how effectively relevant papers are ranked.

Individual query results can also be explored through the Evaluation Results tab.

### Evaluation Files

The evaluation script generates:

- `results/evaluation.csv` — Average performance metrics
- `results/per_query_results.csv` — Individual query metrics
- `results/rankings.csv` — Retrieved papers and relevance judgments
- `results/comparison.png` — Performance comparison chart

## Project Structure

```text
semantic-research-search/
├── data/
├── indexes/
├── results/
├── screenshots/
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── bm25_search.py
│   ├── semantic_search.py
│   ├── hybrid_search.py
│   ├── search_engine.py
│   └── evaluate.py
├── app.py
├── requirements.txt
├── requirements-lock.txt
├── .gitignore
└── README.md
```

The data and indexes directories are generated automatically during execution.

## Limitations

SciFact focuses on scientific literature and uses scientific claims as evaluation queries, so our results may not generalize to every type of research query.

The embedding model may truncate longer abstracts, and relevance judgments may not include every potentially relevant paper.

Our semantic retrieval implementation compares queries against every document embedding, which may become expensive for larger collections.

## Future Work

Potential improvements include testing additional embedding models, tuning BM25 and RRF parameters, experimenting with weighted hybrid retrieval, supporting larger datasets, and adding publication metadata and filtering capabilities.

## Conclusion

Our project demonstrates how traditional keyword-based retrieval and semantic similarity can work together to improve research paper discovery.

Hybrid retrieval achieved the highest Precision@10 and NDCG@10 across all 300 evaluation queries. The interactive application allows users to explore these differences and compare the strengths of each retrieval method.

## References

- BEIR Benchmark: https://github.com/beir-cellar/beir
- SciFact: https://github.com/allenai/scifact
- Sentence Transformers: https://www.sbert.net/
- Embedding Model: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- Rank-BM25: https://github.com/dorianbrown/rank_bm25
- Reciprocal Rank Fusion: https://doi.org/10.1145/1571941.1572114
- Streamlit: https://streamlit.io/
- Chatgpt for formatting and document organization and front end development help, including Streamlit layout, retrieval comparisons, and visualizations: https://chatgpt.com/


## Application Screenshots

### Search Interface

![Search Interface](screenshots/search_interface.png)

### Retrieval Comparison

![Retrieval Comparison](screenshots/retrieval_comparison.png)

### Evaluation Results

![Evaluation Results](screenshots/evaluation_results.png)