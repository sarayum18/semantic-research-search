from pathlib import Path

import pandas as pd
import streamlit as st

from src.search_engine import SearchEngine


ROOT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ROOT_DIR / "results"


st.set_page_config(
    page_title="Research Paper Search",
    page_icon="📚",
    layout="wide"
)


@st.cache_resource
def load_search_engine():
    return SearchEngine()


def display_results(results, method):

    st.subheader(method)

    if not results:
        st.info("No results found.")
        return

    for rank, result in enumerate(results, start=1):

        with st.container(border=True):

            st.markdown(
                f"**{rank}. {result['title']}**"
            )

            st.caption(
                f"Paper ID: {result['doc_id']} | "
                f"Score: {result['score']:.4f}"
            )

            with st.expander("View abstract"):
                st.write(result["abstract"])


st.title("Semantic Search for Research Papers")

st.write(
    "Discover relevant scientific literature using "
    "keyword-based, semantic, and hybrid retrieval."
)

with st.spinner("Loading search engine..."):
    engine = load_search_engine()


with st.sidebar:

    st.header("Search Settings")

    method = st.radio(
        "Retrieval method",
        [
            "BM25",
            "Semantic",
            "Hybrid",
            "Compare All"
        ],
        index=3
    )

    top_k = st.slider(
        "Number of results",
        min_value=1,
        max_value=20,
        value=10
    )

    st.divider()

    st.header("About the Dataset")

    st.write("Dataset: BEIR SciFact")
    st.metric("Research papers", len(engine.corpus))
    st.metric("Evaluation queries", len(engine.queries))

    st.divider()

    st.header("Retrieval Methods")

    st.markdown(
        "**BM25:** Ranks papers based on keyword matching."
    )

    st.markdown(
        "**Semantic:** Uses text embeddings and "
        "cosine similarity to find related papers."
    )

    st.markdown(
        "**Hybrid:** Combines both rankings using "
        "Reciprocal Rank Fusion."
    )


search_tab, evaluation_tab, about_tab = st.tabs([
    "Search Papers",
    "Evaluation Results",
    "About the Project"
])


with search_tab:

    with st.form("search_form"):

        query = st.text_input(
            "Enter your research query",
            placeholder="Effects of sleep on memory"
        )

        submitted = st.form_submit_button(
            "Search",
            type="primary"
        )

    if submitted:

        if not query.strip():
            st.warning("Please enter a search query.")

        else:
            st.session_state["active_query"] = query.strip()

    active_query = st.session_state.get("active_query")

    if active_query:

        st.markdown(f"Results for: **{active_query}**")

        with st.spinner("Searching research papers..."):

            if method == "Compare All":

                all_results = engine.compare(
                    active_query,
                    top_k=top_k
                )

                columns = st.columns(3)

                for column, name in zip(
                    columns,
                    ["BM25", "Semantic", "Hybrid"]
                ):

                    with column:
                        display_results(
                            all_results[name],
                            name
                        )

            else:

                results = engine.search(
                    active_query,
                    method=method,
                    top_k=top_k
                )

                display_results(results, method)

        st.caption(
            "Scores are method-specific and should not "
            "be compared directly across retrieval methods."
        )

    else:

        st.info(
            "Enter a research query above to get started."
        )

        st.markdown("**Example queries:**")

        st.markdown(
            "- Effects of sleep on memory\n"
            "- Cancer treatment using immunotherapy\n"
            "- Exercise and cardiovascular health\n"
            "- Relationship between diet and diabetes"
        )


with evaluation_tab:

    st.header("Retrieval Performance Comparison")

    evaluation_path = RESULTS_DIR / "evaluation.csv"

    if evaluation_path.exists():

        evaluation = pd.read_csv(evaluation_path)

        st.dataframe(
            evaluation.rename(columns={
                "method": "Method",
                "precision_at_10": "Precision@10",
                "ndcg_at_10": "NDCG@10"
            }),
            hide_index=True,
            use_container_width=True
        )

        st.bar_chart(
            evaluation.set_index("method")[
                ["precision_at_10", "ndcg_at_10"]
            ]
        )

        st.subheader("Evaluation Metrics")

        st.markdown(
            "**Precision@10:** The fraction of the top "
            "10 retrieved papers that are relevant."
        )

        st.markdown(
            "**NDCG@10:** Measures ranking quality by "
            "giving more credit to relevant papers "
            "appearing near the top."
        )

        per_query_path = (
            RESULTS_DIR / "per_query_results.csv"
        )

        if per_query_path.exists():

            st.subheader("Individual Query Results")

            per_query = pd.read_csv(
                per_query_path,
                dtype={"query_id": str}
            )

            selected_query = st.selectbox(
                "Select an evaluation query",
                per_query["query"].unique()
            )

            selected_results = per_query[
                per_query["query"] == selected_query
            ]

            st.dataframe(
                selected_results[
                    [
                        "method",
                        "precision_at_10",
                        "ndcg_at_10"
                    ]
                ],
                hide_index=True,
                use_container_width=True
            )

    else:

        st.warning(
            "Evaluation results have not been generated."
        )

        st.code("python -m src.evaluate", language="bash")


with about_tab:

    st.header("About This Project")

    st.write(
        "This project investigates whether semantic "
        "similarity and hybrid retrieval can improve "
        "research paper search compared with traditional "
        "keyword-based retrieval."
    )

    st.subheader("System Architecture")

    st.markdown("""
    1. Load research papers from the SciFact dataset.
    2. Build a BM25 keyword index.
    3. Generate and cache document embeddings.
    4. Retrieve papers using BM25 and cosine similarity.
    5. Combine rankings using Reciprocal Rank Fusion.
    6. Evaluate retrieval performance using Precision@10
       and NDCG@10.
    """)

    st.subheader("Technologies")

    st.markdown("""
    - Python
    - Rank-BM25
    - Sentence Transformers
    - NumPy
    - Pandas
    - Streamlit
    """)

    st.subheader("Limitations")

    st.write(
        "The dataset focuses on scientific literature "
        "and uses scientific claims as evaluation queries. "
        "The embedding model may truncate long abstracts, "
        "and the relevance judgments may not include "
        "every potentially relevant paper."
    )