from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
from scipy import stats
from langchain_core.tools import tool

def make_tools(session) -> List[Any]:
    """Factory function to instantiate tools with access to shared session state."""

    @tool
    def variance_filter_tool(threshold: float = 0.0) -> Dict[str, Any]:
        """Flag near-constant terms by population variance (ddof=0) for removal.

        Args:
            threshold: Minimum population variance required to retain a term (strictly greater than).

        Returns:
            Dict containing result_id, threshold, total_terms, retained_terms_count, dropped_terms_count, and retained_terms_preview.
        """
        if session.feature_matrix is None or session.feature_names is None:
            result_id = session.next_result_id("variance_filter")
            summary = {
                "result_id": result_id,
                "error": "No feature_matrix or feature_names available in session."
            }
            session.store_result("variance_filter_tool", {"threshold": threshold}, summary)
            return summary

        X = session.feature_matrix
        feature_names = np.array(session.feature_names)
        n_docs = X.shape[0]

        if n_docs == 0 or X.shape[1] == 0:
            result_id = session.next_result_id("variance_filter")
            summary = {
                "result_id": result_id,
                "error": "Feature matrix is empty."
            }
            session.store_result("variance_filter_tool", {"threshold": threshold}, summary)
            return summary

        # Compute population variance directly on sparse matrix without .toarray()
        # E[X] = column mean
        mean = np.ravel(X.mean(axis=0))
        
        # E[X^2] = column mean of squared elements
        X_squared = X.copy()
        X_squared.data = X_squared.data ** 2
        mean_sq = np.ravel(X_squared.mean(axis=0))

        # Population variance (ddof=0): E[X^2] - (E[X])^2
        variances = mean_sq - (mean ** 2)

        # Full DataFrame sorted from largest to smallest variance
        df_report = pd.DataFrame({
            "term": feature_names,
            "variance": variances
        }).sort_values(by="variance", ascending=False).reset_index(drop=True)

        # Strictly greater than threshold
        kept_df = df_report[df_report["variance"] > threshold]

        retained_terms_all = kept_df["term"].tolist()
        total_terms = len(feature_names)
        retained_count = len(retained_terms_all)
        dropped_count = total_terms - retained_count

        result_id = session.next_result_id("variance_filter")
        summary = {
            "result_id": result_id,
            "threshold": threshold,
            "total_terms": total_terms,
            "retained_terms_count": retained_count,
            "dropped_terms_count": dropped_count,
            "retained_terms_preview": retained_terms_all[:20]
        }

        # full_report must have term in 1st col, variance in 2nd col, sorted largest to smallest
        session.store_result(
            "variance_filter_tool",
            {"threshold": threshold},
            summary,
            full_report=df_report
        )
        return summary

    @tool
    def pearson_filter_tool(target_class: str) -> Dict[str, Any]:
        """Compute Pearson correlation between each term's count and a target class label (one-vs-rest).

        Args:
            target_class: The category name to correlate against (1 for matching documents, 0 for others).

        Returns:
            Dict containing result_id, target_class, total_terms, and top 20 terms sorted by absolute Pearson correlation.
        """
        if session.feature_matrix is None or session.feature_names is None:
            result_id = session.next_result_id("pearson_filter")
            summary = {
                "result_id": result_id,
                "error": "No feature_matrix or feature_names available in session."
            }
            session.store_result("pearson_filter_tool", {"target_class": target_class}, summary)
            return summary

        if session.labels is None:
            result_id = session.next_result_id("pearson_filter")
            summary = {
                "result_id": result_id,
                "error": "No labels available in session."
            }
            session.store_result("pearson_filter_tool", {"target_class": target_class}, summary)
            return summary

        X = session.feature_matrix
        feature_names = np.array(session.feature_names)
        n_docs = X.shape[0]

        if n_docs == 0 or X.shape[1] == 0:
            result_id = session.next_result_id("pearson_filter")
            summary = {
                "result_id": result_id,
                "error": "Feature matrix is empty."
            }
            session.store_result("pearson_filter_tool", {"target_class": target_class}, summary)
            return summary

        # 1-vs-rest binary label vector y using session.labels
        labels = np.asarray(session.labels)
        y = (labels == target_class).astype(float)

        # Means
        y_mean = np.mean(y)
        x_mean = np.ravel(X.mean(axis=0))

        # Variances (ddof=0)
        y_var = np.var(y)
        X_squared = X.copy()
        X_squared.data = X_squared.data ** 2
        x_var = np.ravel(X_squared.mean(axis=0)) - (x_mean ** 2)

        # Covariance: E[X * y] - E[X] * E[y]
        # X^T @ y gives sum(X_i * y_i) per column
        xy_sum = np.ravel(X.T.dot(y))
        xy_mean = xy_sum / n_docs
        cov_xy = xy_mean - (x_mean * y_mean)

        # Pearson r = cov(X, y) / sqrt(var(X) * var(y))
        denom = np.sqrt(x_var * y_var)
        with np.errstate(divide='ignore', invalid='ignore'):
            r_values = cov_xy / denom

        # Handle zero variance or invalid values -> fill NaN/Inf with 0.0
        r_values = np.nan_to_num(r_values, nan=0.0, posinf=0.0, neginf=0.0)

        # Full report DataFrame: term in 1st col, pearson_r in 2nd col
        df_report = pd.DataFrame({
            "term": feature_names,
            "pearson_r": r_values
        })

        # Sort by absolute correlation descending
        df_report["abs_r"] = df_report["pearson_r"].abs()
        df_report = df_report.sort_values(by="abs_r", ascending=False).drop(columns=["abs_r"]).reset_index(drop=True)

        result_id = session.next_result_id("pearson_filter")
        summary = {
            "result_id": result_id,
            "target_class": target_class,
            "total_terms": len(feature_names),
            "top_terms": df_report.head(20).to_dict(orient="records")
        }

        session.store_result(
            "pearson_filter_tool",
            {"target_class": target_class},
            summary,
            full_report=df_report
        )
        return summary

    @tool
    def spearman_filter_tool(target_class: str, max_terms: int = 1500) -> Dict[str, Any]:
        """Compute Spearman rank correlation between term counts and a target class label (one-vs-rest).

        Args:
            target_class: The category name to correlate against (1 for matching documents, 0 for others).
            max_terms: Maximum number of top-variance terms to evaluate (default 1500).

        Returns:
            Dict containing result_id, target_class, total_terms, max_terms_evaluated, and top 20 terms sorted by absolute Spearman correlation.
        """
        if session.feature_matrix is None or session.feature_names is None:
            result_id = session.next_result_id("spearman_filter")
            summary = {
                "result_id": result_id,
                "error": "No feature_matrix or feature_names available in session."
            }
            session.store_result("spearman_filter_tool", {"target_class": target_class, "max_terms": max_terms}, summary)
            return summary

        if session.labels is None:
            result_id = session.next_result_id("spearman_filter")
            summary = {
                "result_id": result_id,
                "error": "No labels available in session."
            }
            session.store_result("spearman_filter_tool", {"target_class": target_class, "max_terms": max_terms}, summary)
            return summary

        X = session.feature_matrix
        feature_names = np.array(session.feature_names)
        n_docs, n_terms = X.shape

        if n_docs == 0 or n_terms == 0:
            result_id = session.next_result_id("spearman_filter")
            summary = {
                "result_id": result_id,
                "error": "Feature matrix is empty."
            }
            session.store_result("spearman_filter_tool", {"target_class": target_class, "max_terms": max_terms}, summary)
            return summary

        # Target vector y using session.labels
        labels = np.asarray(session.labels)
        y = (labels == target_class).astype(float)

        # Select top max_terms by variance first if n_terms exceeds max_terms
        if n_terms > max_terms:
            x_mean = np.ravel(X.mean(axis=0))
            X_sq = X.copy()
            X_sq.data = X_sq.data ** 2
            x_var = np.ravel(X_sq.mean(axis=0)) - (x_mean ** 2)
            top_indices = np.argsort(x_var)[::-1][:max_terms]
            X_sub = X[:, top_indices].toarray()
            sub_feature_names = feature_names[top_indices]
        else:
            X_sub = X.toarray()
            sub_feature_names = feature_names

        # Compute ranks for X_sub (column-wise) and y
        X_ranks = stats.rankdata(X_sub, axis=0)
        y_ranks = stats.rankdata(y)

        # Pearson correlation on ranks
        y_r_mean = np.mean(y_ranks)
        y_r_var = np.var(y_ranks)

        x_r_mean = np.mean(X_ranks, axis=0)
        x_r_var = np.var(X_ranks, axis=0)

        cov_xy = np.mean((X_ranks - x_r_mean) * (y_ranks[:, None] - y_r_mean), axis=0)

        denom = np.sqrt(x_r_var * y_r_var)
        with np.errstate(divide='ignore', invalid='ignore'):
            rho_values = cov_xy / denom

        rho_values = np.nan_to_num(rho_values, nan=0.0, posinf=0.0, neginf=0.0)

        # Full report DataFrame: term in 1st col, spearman_r in 2nd col
        df_report = pd.DataFrame({
            "term": sub_feature_names,
            "spearman_r": rho_values
        })

        df_report["abs_r"] = df_report["spearman_r"].abs()
        df_report = df_report.sort_values(by="abs_r", ascending=False).drop(columns=["abs_r"]).reset_index(drop=True)

        result_id = session.next_result_id("spearman_filter")
        summary = {
            "result_id": result_id,
            "target_class": target_class,
            "total_terms": n_terms,
            "max_terms_evaluated": min(n_terms, max_terms),
            "top_terms": df_report.head(20).to_dict(orient="records")
        }

        session.store_result(
            "spearman_filter_tool",
            {"target_class": target_class, "max_terms": max_terms},
            summary,
            full_report=df_report
        )
        return summary

    return [variance_filter_tool, pearson_filter_tool, spearman_filter_tool]
