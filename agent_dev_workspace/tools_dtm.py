from typing import List, Optional, Dict, Any
from langchain_core.tools import tool
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer


def make_tools(session):
    @tool
    def build_dtm_tool(
        text_column: str = "text",
        min_df: int = 1,
        max_df: float = 1.0,
        max_features: Optional[int] = None,
        ngram_range: List[int] = [1, 1],
    ) -> Dict[str, Any]:
        """Build a Document-Term Matrix (DTM) from the text column in session.dataframe.

        Args:
            text_column: Name of the column containing document text (default: 'text').
            min_df: Minimum document frequency for terms (default: 1).
            max_df: Maximum document frequency ratio/count for terms (default: 1.0).
            max_features: Maximum number of terms to keep (default: None).
            ngram_range: Range of n-grams as [min_n, max_n] (default: [1, 1]).

        Returns:
            Dict containing result_id, n_documents, n_terms, non_zero, total_elements, and sparsity_pct.
        """
        if session.dataframe is None:
            raise ValueError("No dataset loaded in session. Call load_dataset_tool first.")

        if text_column not in session.dataframe.columns:
            raise ValueError(f"Column '{text_column}' not found in working dataframe.")

        texts = session.dataframe[text_column].fillna("").astype(str)

        ngram_tuple = (ngram_range[0], ngram_range[1]) if len(ngram_range) >= 2 else (1, 1)

        vectorizer = CountVectorizer(
            min_df=min_df,
            max_df=max_df,
            max_features=max_features,
            ngram_range=ngram_tuple,
        )

        dtm = vectorizer.fit_transform(texts)
        session.feature_matrix = dtm
        session.feature_names = list(vectorizer.get_feature_names_out())
        session.artifacts["count_vectorizer"] = vectorizer

        if "category_name" in session.dataframe.columns:
            session.set_labels(session.dataframe["category_name"].values)
        elif "label" in session.dataframe.columns:
            session.set_labels(session.dataframe["label"].values)

        n_rows, n_cols = dtm.shape
        non_zero = int(dtm.nnz)
        total_elements = int(n_rows * n_cols)
        sparsity_pct = float(100.0 * (1.0 - non_zero / total_elements)) if total_elements > 0 else 0.0

        result_id = session.next_result_id("build_dtm")
        summary = {
            "result_id": result_id,
            "n_documents": n_rows,
            "n_terms": n_cols,
            "non_zero": non_zero,
            "total_elements": total_elements,
            "sparsity_pct": round(sparsity_pct, 4),
        }

        args = {
            "text_column": text_column,
            "min_df": min_df,
            "max_df": max_df,
            "max_features": max_features,
            "ngram_range": ngram_range,
        }

        session.store_result("build_dtm_tool", args, summary)
        return summary

    @tool
    def term_frequency_tool(
        top_n: Optional[int] = 20,
    ) -> Dict[str, Any]:
        """Aggregate term frequencies across all documents in session.feature_matrix.

        Args:
            top_n: Number of top terms to return in the summary (default: 20). Pass None to return all terms.

        Returns:
            Dict containing result_id, n_terms_reported, total_terms, term_frequencies, and top_term.
        """
        if session.feature_matrix is None or session.feature_names is None:
            raise ValueError("No Document-Term Matrix found in session. Call build_dtm_tool first.")

        counts = np.asarray(session.feature_matrix.sum(axis=0)).ravel()
        term_freqs = [
            {"term": term, "frequency": int(cnt)}
            for term, cnt in zip(session.feature_names, counts)
        ]
        term_freqs.sort(key=lambda x: x["frequency"], reverse=True)

        reported_freqs = term_freqs[:top_n] if top_n is not None else term_freqs

        df_report = pd.DataFrame(term_freqs)

        result_id = session.next_result_id("term_freq")
        summary = {
            "result_id": result_id,
            "n_terms_reported": len(reported_freqs),
            "total_terms": len(session.feature_names),
            "term_frequencies": reported_freqs,
            "top_term": reported_freqs[0] if len(reported_freqs) > 0 else None,
        }

        args = {"top_n": top_n}
        session.store_result("term_frequency_tool", args, summary, full_report=df_report)
        return summary

    @tool
    def dtm_heatmap_tool(
        n_terms: int = 20,
        n_documents: int = 20,
    ) -> Dict[str, Any]:
        """Generate a heatmap of a slice of the raw Document-Term Matrix (DTM).

        Args:
            n_terms: Number of terms (columns) to slice from the DTM (default: 20).
            n_documents: Number of documents (rows) to slice from the DTM (default: 20).

        Returns:
            Dict containing result_id, n_documents_sliced, n_terms_sliced, term_labels, doc_labels, and sliced_matrix.
        """
        if session.feature_matrix is None or session.feature_names is None:
            raise ValueError("No Document-Term Matrix found in session. Call build_dtm_tool first.")

        total_docs, total_terms = session.feature_matrix.shape
        num_docs = min(n_documents, total_docs)
        num_terms = min(n_terms, total_terms)

        sliced_mat = session.feature_matrix[0:num_docs, 0:num_terms].toarray()
        term_labels = session.feature_names[0:num_terms]
        doc_labels = [f"Doc_{i}" for i in range(num_docs)]

        fig, ax = plt.subplots(figsize=(max(6, num_terms * 0.8), max(4, num_docs * 0.5)))
        sns.heatmap(
            sliced_mat,
            annot=True,
            fmt="d",
            cmap="YlGnBu",
            xticklabels=term_labels,
            yticklabels=doc_labels,
            ax=ax,
        )
        ax.set_title(f"DTM Heatmap (Top-Left {num_docs}x{num_terms} Slice)")
        ax.set_xlabel("Terms")
        ax.set_ylabel("Documents")
        plt.tight_layout()

        session.pending_figure = fig

        result_id = session.next_result_id("dtm_heatmap")
        summary = {
            "result_id": result_id,
            "n_documents_sliced": num_docs,
            "n_terms_sliced": num_terms,
            "term_labels": term_labels,
            "doc_labels": doc_labels,
            "sliced_matrix": sliced_mat.tolist(),
        }

        args = {"n_terms": n_terms, "n_documents": n_documents}
        session.store_result("dtm_heatmap_tool", args, summary)
        return summary

    return [build_dtm_tool, term_frequency_tool, dtm_heatmap_tool]
