from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from langchain_core.tools import tool

def make_tools(session) -> List[Any]:
    """Factory function to instantiate exploration tools with access to shared session state."""

    @tool
    def feature_correlation_matrix_tool() -> Dict[str, Any]:
        """Compute Pearson correlation matrix across top-20 terms by variance over global DTM and produce heatmap.

        Returns:
            Dict containing result_id, terms, and correlation_matrix (as nested list).
        """
        if session.feature_matrix is None or session.feature_names is None:
            result_id = session.next_result_id("feature_correlation_matrix")
            summary = {
                "result_id": result_id,
                "error": "No feature_matrix or feature_names available in session."
            }
            session.store_result("feature_correlation_matrix_tool", {}, summary)
            return summary

        X = session.feature_matrix
        feature_names = np.array(session.feature_names)
        n_docs, n_terms = X.shape

        if n_docs == 0 or n_terms == 0:
            result_id = session.next_result_id("feature_correlation_matrix")
            summary = {
                "result_id": result_id,
                "error": "Feature matrix is empty."
            }
            session.store_result("feature_correlation_matrix_tool", {}, summary)
            return summary

        # 1. Compute each term's variance across all documents (ddof=0)
        mean = np.ravel(X.mean(axis=0))
        X_sq = X.copy()
        X_sq.data = X_sq.data ** 2
        mean_sq = np.ravel(X_sq.mean(axis=0))
        variances = mean_sq - (mean ** 2)

        # 2. Top 20 terms by variance (or all if fewer than 20)
        top_k = min(20, n_terms)
        top_indices = np.argsort(variances)[::-1][:top_k]

        selected_terms = feature_names[top_indices].tolist()
        X_top = X[:, top_indices].toarray()

        # 3. Compute Pearson correlation matrix across selected terms (columns of X_top)
        # np.corrcoef expects variables as rows, so transpose X_top
        corr_matrix = np.corrcoef(X_top, rowvar=False)

        # Handle zero variance terms that result in NaNs in corrcoef
        corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)

        # 4. Build heatmap plot and set on session.pending_figure
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            corr_matrix,
            xticklabels=selected_terms,
            yticklabels=selected_terms,
            annot=True,
            fmt=".4f",
            cmap="vlag",
            ax=ax
        )
        ax.set_title("Top Term Feature Correlation Matrix")
        plt.tight_layout()
        session.pending_figure = fig

        corr_list = corr_matrix.tolist()

        result_id = session.next_result_id("feature_correlation_matrix")
        summary = {
            "result_id": result_id,
            "terms": selected_terms,
            "correlation_matrix": corr_list
        }

        session.store_result(
            "feature_correlation_matrix_tool",
            {},
            summary
        )
        return summary

    @tool
    def cosine_similarity_tool(
        doc_index_a: Optional[int] = None,
        doc_index_b: Optional[int] = None,
        text_a: Optional[str] = None,
        text_b: Optional[str] = None
    ) -> Dict[str, Any]:
        """Compute cosine similarity between two documents (indices or text) using raw counts.

        Args:
            doc_index_a: Row index in session.feature_matrix for document A.
            doc_index_b: Row index in session.feature_matrix for document B.
            text_a: Optional raw text for document A (vectorized via session.artifacts['count_vectorizer']).
            text_b: Optional raw text for document B (vectorized via session.artifacts['count_vectorizer']).

        Returns:
            Dict containing result_id and cosine_similarity score.
        """
        def get_vector(doc_idx: Optional[int], text: Optional[str]):
            if text is not None:
                vectorizer = session.artifacts.get("count_vectorizer")
                if vectorizer is None:
                    return None, "count_vectorizer not found in session.artifacts."
                vec = vectorizer.transform([text]).toarray()[0]
                return vec, None
            elif doc_idx is not None:
                if session.feature_matrix is None:
                    return None, "No feature_matrix available in session."
                if doc_idx < 0 or doc_idx >= session.feature_matrix.shape[0]:
                    return None, f"Document index {doc_idx} out of bounds."
                vec = session.feature_matrix[doc_idx].toarray()[0]
                return vec, None
            else:
                return None, "Neither document index nor text was provided."

        vec_a, err_a = get_vector(doc_index_a, text_a)
        vec_b, err_b = get_vector(doc_index_b, text_b)

        if err_a or err_b:
            result_id = session.next_result_id("cosine_similarity")
            summary = {
                "result_id": result_id,
                "error": err_a or err_b
            }
            session.store_result("cosine_similarity_tool", {"doc_index_a": doc_index_a, "doc_index_b": doc_index_b, "text_a": text_a, "text_b": text_b}, summary)
            return summary

        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)

        # Zero vector handling -> return 0.0 without NaN or division-by-zero
        if norm_a == 0.0 or norm_b == 0.0:
            sim = 0.0
        else:
            sim = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))

        result_id = session.next_result_id("cosine_similarity")
        summary = {
            "result_id": result_id,
            "cosine_similarity": round(sim, 4)
        }

        session.store_result(
            "cosine_similarity_tool",
            {
                "doc_index_a": doc_index_a,
                "doc_index_b": doc_index_b,
                "text_a": text_a,
                "text_b": text_b
            },
            summary
        )
        return summary

    return [feature_correlation_matrix_tool, cosine_similarity_tool]
