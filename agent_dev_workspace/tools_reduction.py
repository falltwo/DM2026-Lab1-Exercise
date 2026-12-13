from typing import Dict, Any, List, Optional, Literal
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap
from sklearn.preprocessing import OneHotEncoder
from langchain_core.tools import tool

def make_tools(session) -> List[Any]:
    """Factory function to instantiate reduction tools with access to shared session state."""

    @tool
    def reduce_dimensions_tool(
        method: Literal["pca", "tsne", "umap"] = "pca",
        random_state: Optional[int] = None,
        perplexity: float = 30.0,
        n_neighbors: int = 15
    ) -> Dict[str, Any]:
        """Reduce feature_matrix to 2 dimensions using PCA, t-SNE, or UMAP, and plot scatter plot.

        Args:
            method: Dimensionality reduction technique ('pca', 'tsne', or 'umap'). Default is 'pca'.
            random_state: Random seed for reproducible output.
            perplexity: Perplexity parameter for t-SNE (default 30.0).
            n_neighbors: Number of neighbors parameter for UMAP (default 15).

        Returns:
            Dict containing result_id, method, n_components, and optionally explained_variance_ratio.
        """
        if session.feature_matrix is None:
            result_id = session.next_result_id("reduce_dimensions")
            summary = {
                "result_id": result_id,
                "error": "No feature_matrix available in session."
            }
            session.store_result("reduce_dimensions_tool", {"method": method}, summary)
            return summary

        X = session.feature_matrix.toarray()
        n_docs, n_terms = X.shape

        if n_docs == 0 or n_terms == 0:
            result_id = session.next_result_id("reduce_dimensions")
            summary = {
                "result_id": result_id,
                "error": "Feature matrix is empty."
            }
            session.store_result("reduce_dimensions_tool", {"method": method}, summary)
            return summary

        labels = session.labels if session.labels is not None else np.array(["unlabeled"] * n_docs)
        labels = np.asarray(labels)

        explained_variance_ratio = None

        if method == "pca":
            model = PCA(n_components=2, random_state=random_state)
            coords = model.fit_transform(X)
            explained_variance_ratio = [float(v) for v in model.explained_variance_ratio_]
        elif method == "tsne":
            model = TSNE(n_components=2, perplexity=perplexity, random_state=random_state)
            coords = model.fit_transform(X)
        elif method == "umap":
            model = umap.UMAP(n_components=2, n_neighbors=n_neighbors, random_state=random_state)
            coords = model.fit_transform(X)
        else:
            result_id = session.next_result_id("reduce_dimensions")
            summary = {
                "result_id": result_id,
                "error": f"Unsupported method '{method}'."
            }
            session.store_result("reduce_dimensions_tool", {"method": method}, summary)
            return summary

        # Scatter plot of reduced 2D coordinates colored by category / label
        df_plot = pd.DataFrame({
            "Dim 1": coords[:, 0],
            "Dim 2": coords[:, 1],
            "category": labels
        })

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.scatterplot(
            data=df_plot,
            x="Dim 1",
            y="Dim 2",
            hue="category",
            style="category",
            ax=ax,
            s=80
        )
        ax.set_title(f"2D {method.upper()} Projection")
        plt.tight_layout()
        session.pending_figure = fig

        # Save coordinates to session.artifacts
        session.artifacts[f"reduced_coords_{method}"] = coords

        # Create full_report DataFrame containing coordinates
        full_report = pd.DataFrame({
            "doc_index": list(range(n_docs)),
            "category": labels,
            "dim1": coords[:, 0],
            "dim2": coords[:, 1]
        })

        result_id = session.next_result_id("reduce_dimensions")
        summary = {
            "result_id": result_id,
            "method": method,
            "n_components": 2
        }

        if explained_variance_ratio is not None:
            summary["explained_variance_ratio"] = explained_variance_ratio

        session.store_result(
            "reduce_dimensions_tool",
            {
                "method": method,
                "random_state": random_state,
                "perplexity": perplexity,
                "n_neighbors": n_neighbors
            },
            summary,
            full_report=full_report
        )
        return summary

    @tool
    def binarize_labels_tool() -> Dict[str, Any]:
        """Binarize category labels from session.labels into one-hot encoded integer vectors (1 column per class).

        Returns:
            Dict containing result_id, classes, n_columns, preview, and dataframe_updated status.
        """
        if session.labels is None or len(session.labels) == 0:
            result_id = session.next_result_id("binarize_labels")
            summary = {
                "result_id": result_id,
                "error": "No labels available in session."
            }
            session.store_result("binarize_labels_tool", {}, summary)
            return summary

        labels = np.asarray(session.labels)
        n_docs = len(labels)

        # One-hot encode using OneHotEncoder with sparse_output=False to ensure 1 col per class
        encoder = OneHotEncoder(sparse_output=False, dtype=int)
        encoded_matrix = encoder.fit_transform(labels.reshape(-1, 1))
        classes = [str(c) for c in encoder.categories_[0]]

        df_binarized = pd.DataFrame(encoded_matrix, columns=classes, dtype=int)

        # Store full encoded matrix in session.artifacts
        session.artifacts["binarized_labels"] = df_binarized

        # Length alignment check with session.dataframe
        dataframe_updated = False
        note = None

        if session.dataframe is not None:
            if len(session.dataframe) == n_docs:
                bin_category_list = df_binarized.values.tolist()
                session.dataframe["bin_category"] = bin_category_list
                dataframe_updated = True
            else:
                note = f"Skipped adding bin_category to session.dataframe: row count mismatch ({len(session.dataframe)} vs {n_docs})."
        else:
            note = "No session.dataframe available to update."

        preview = df_binarized.head(5).to_dict(orient="records")

        result_id = session.next_result_id("binarize_labels")
        summary = {
            "result_id": result_id,
            "classes": classes,
            "n_columns": len(classes),
            "preview": preview,
            "dataframe_updated": dataframe_updated
        }
        if note:
            summary["note"] = note

        session.store_result("binarize_labels_tool", {}, summary, full_report=df_binarized)
        return summary

    return [reduce_dimensions_tool, binarize_labels_tool]
