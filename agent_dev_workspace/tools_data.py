from typing import Dict, Any, List, Optional
import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
from langchain_core.tools import tool

def make_tools(session) -> List[Any]:
    """Factory function to instantiate tools with access to shared session state."""

    @tool
    def check_missing_tool(text_column: str = "text") -> Dict[str, Any]:
        """Check for missing, NaN, empty, or whitespace-only text values in the working dataset.

        Args:
            text_column: The name of the column containing document text (default is 'text').

        Returns:
            Dict containing result_id, missing_count, missing_indices, and total_rows.
        """
        if session.dataframe is None or session.dataframe.empty:
            result_id = session.next_result_id("check_missing")
            summary = {
                "result_id": result_id,
                "error": "No dataframe loaded in session."
            }
            session.store_result("check_missing_tool", {"text_column": text_column}, summary)
            return summary

        df = session.dataframe

        if text_column not in df.columns:
            result_id = session.next_result_id("check_missing")
            summary = {
                "result_id": result_id,
                "error": f"Column '{text_column}' not found in dataset."
            }
            session.store_result("check_missing_tool", {"text_column": text_column}, summary)
            return summary

        # Identify NaN, empty string, or whitespace-only strings
        series = df[text_column]
        is_missing = series.isna() | (series.astype(str).str.strip() == "")
        
        missing_indices = df.index[is_missing].tolist()
        missing_count = len(missing_indices)
        total_rows = len(df)

        result_id = session.next_result_id("check_missing")
        summary = {
            "result_id": result_id,
            "text_column": text_column,
            "missing_count": missing_count,
            "missing_indices": [int(idx) for idx in missing_indices],
            "total_rows": total_rows
        }

        session.store_result("check_missing_tool", {"text_column": text_column}, summary)
        return summary

    @tool
    def check_duplicates_tool(drop: bool = False, text_column: str = "text") -> Dict[str, Any]:
        """Check for duplicate documents in the dataset and optionally drop all copies of duplicate rows.

        Args:
            drop: If True, drops all copies of duplicate rows using keep=False. Default is False.
            text_column: The column name to check for duplicates (default is 'text').

        Returns:
            Dict containing result_id, duplicate_count, duplicate_indices, dropped, and remaining_rows.
        """
        if session.dataframe is None or session.dataframe.empty:
            result_id = session.next_result_id("check_duplicates")
            summary = {
                "result_id": result_id,
                "error": "No dataframe loaded in session."
            }
            session.store_result("check_duplicates_tool", {"drop": drop, "text_column": text_column}, summary)
            return summary

        df = session.dataframe
        check_cols = [text_column] if text_column in df.columns else None

        # Find duplicate rows (keep='first' to identify duplicate occurrences, or keep=False to find all duplicate copies)
        dup_mask_first = df.duplicated(subset=check_cols, keep="first")
        dup_mask_all = df.duplicated(subset=check_cols, keep=False)

        duplicate_indices = df.index[dup_mask_all].tolist()
        duplicate_count = int(dup_mask_first.sum())

        result_id = session.next_result_id("check_duplicates")

        if drop:
            # Drop every copy of duplicated rows matching Master's keep=False behavior
            session.dataframe = df.drop_duplicates(subset=check_cols, keep=False).reset_index(drop=True)

        remaining_rows = len(session.dataframe)

        summary = {
            "result_id": result_id,
            "duplicate_count": duplicate_count,
            "duplicate_indices": [int(idx) for idx in duplicate_indices],
            "dropped": drop,
            "remaining_rows": remaining_rows
        }

        session.store_result("check_duplicates_tool", {"drop": drop, "text_column": text_column}, summary)
        return summary

    @tool
    def sample_data_tool(
        n: Optional[int] = None,
        frac: Optional[float] = None,
        replace_session_dataframe: bool = False,
        random_state: Optional[int] = None
    ) -> Dict[str, Any]:
        """Sample rows from the active working DataFrame.

        Args:
            n: Number of items to sample.
            frac: Fraction of items to sample (e.g. 0.5 for 50%).
            replace_session_dataframe: If True, updates session.dataframe with the sampled subset. Default False.
            random_state: Random seed for reproducible sampling.

        Returns:
            Dict containing result_id, sample_size, sampled_indices_preview, replaced_session_dataframe, and total_original_rows.
        """
        if session.dataframe is None or session.dataframe.empty:
            result_id = session.next_result_id("sample_data")
            summary = {
                "result_id": result_id,
                "error": "No dataframe loaded in session."
            }
            session.store_result("sample_data_tool", {"n": n, "frac": frac}, summary)
            return summary

        df = session.dataframe
        total_original_rows = len(df)

        if n is None and frac is None:
            n = min(5, total_original_rows)

        sampled_df = df.sample(n=n, frac=frac, random_state=random_state)
        sampled_indices = [int(idx) for idx in sampled_df.index.tolist()]

        session.artifacts["sampled_dataframe"] = sampled_df
        session.artifacts["sampled_indices"] = sampled_indices

        if replace_session_dataframe:
            session.dataframe = sampled_df

        result_id = session.next_result_id("sample_data")
        summary = {
            "result_id": result_id,
            "sample_size": len(sampled_df),
            "sampled_indices_preview": sampled_indices[:20],
            "replaced_session_dataframe": replace_session_dataframe,
            "total_original_rows": total_original_rows
        }

        session.store_result("sample_data_tool", {"n": n, "frac": frac, "random_state": random_state}, summary, full_report=sampled_df)
        return summary

    @tool
    def describe_data_tool(text_column: str = "text", category_column: str = "category_name") -> Dict[str, Any]:
        """Compute text length statistics overall and per category, and create a box plot figure.

        Args:
            text_column: Name of the text column (default 'text').
            category_column: Name of the category column (default 'category_name').

        Returns:
            Dict containing result_id, overall_stats, and per_category_stats.
        """
        if session.dataframe is None or session.dataframe.empty:
            result_id = session.next_result_id("describe_data")
            summary = {
                "result_id": result_id,
                "error": "No dataframe loaded in session."
            }
            session.store_result("describe_data_tool", {"text_column": text_column}, summary)
            return summary

        df = session.dataframe
        if text_column not in df.columns:
            result_id = session.next_result_id("describe_data")
            summary = {
                "result_id": result_id,
                "error": f"Column '{text_column}' not found in dataset."
            }
            session.store_result("describe_data_tool", {"text_column": text_column}, summary)
            return summary

        df_work = df.copy()
        df_work["text_length"] = df_work[text_column].fillna("").astype(str).apply(len)

        # Overall statistics
        overall_desc = df_work["text_length"].describe().to_dict()

        # Per-category statistics
        cat_col = category_column if category_column in df_work.columns else ("category" if "category" in df_work.columns else None)
        per_category_stats = {}

        if cat_col is not None:
            grouped = df_work.groupby(cat_col)["text_length"].describe()
            for cat, row in grouped.iterrows():
                per_category_stats[str(cat)] = row.to_dict()

            # Plotting box plot
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.boxplot(data=df_work, x=cat_col, y="text_length", ax=ax)
            ax.set_title(f"Text Length Distribution by {cat_col}")
            ax.set_xlabel(cat_col)
            ax.set_ylabel("Text Length (characters)")
            plt.tight_layout()
            session.pending_figure = fig

        result_id = session.next_result_id("describe_data")
        summary = {
            "result_id": result_id,
            "overall_stats": overall_desc,
            "per_category_stats": per_category_stats
        }

        full_report = df_work[[text_column, "text_length"] + ([cat_col] if cat_col else [])]
        session.store_result("describe_data_tool", {"text_column": text_column, "category_column": category_column}, summary, full_report=full_report)
        return summary

    @tool
    def inspect_data_tool(n: int = 5) -> Dict[str, Any]:
        """Inspect the first n rows of the working DataFrame without modifying it.

        Args:
            n: Number of rows to peek at (default is 5).

        Returns:
            Dict containing result_id, total_rows, total_columns, columns, and preview.
        """
        if session.dataframe is None or session.dataframe.empty:
            result_id = session.next_result_id("inspect_data")
            summary = {
                "result_id": result_id,
                "error": "No dataframe loaded in session."
            }
            session.store_result("inspect_data_tool", {"n": n}, summary)
            return summary

        df = session.dataframe
        peek_df = df.head(n)

        preview = []
        for _, row in peek_df.iterrows():
            row_dict = {}
            for col in peek_df.columns:
                val = row[col]
                if isinstance(val, str) and len(val) > 120:
                    val = val[:117] + "..."
                elif isinstance(val, (np.integer, int)):
                    val = int(val)
                elif isinstance(val, (np.floating, float)):
                    val = float(val) if not np.isnan(val) else None
                row_dict[str(col)] = val
            preview.append(row_dict)

        result_id = session.next_result_id("inspect_data")
        summary = {
            "result_id": result_id,
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "columns": list(df.columns),
            "preview": preview
        }

        session.store_result("inspect_data_tool", {"n": n}, summary, full_report=peek_df)
        return summary

    @tool
    def tokenize_tool(text_column: str = "text") -> Dict[str, Any]:
        """Tokenize each document's text into unigrams using NLTK word_tokenize after lowercasing.

        Args:
            text_column: Column name containing text to tokenize (default 'text').

        Returns:
            Dict containing result_id, n_documents, total_tokens, and first_doc_preview.
        """
        if session.dataframe is None or session.dataframe.empty:
            result_id = session.next_result_id("tokenize")
            summary = {
                "result_id": result_id,
                "error": "No dataframe loaded in session."
            }
            session.store_result("tokenize_tool", {"text_column": text_column}, summary)
            return summary

        df = session.dataframe
        if text_column not in df.columns:
            result_id = session.next_result_id("tokenize")
            summary = {
                "result_id": result_id,
                "error": f"Column '{text_column}' not found in dataset."
            }
            session.store_result("tokenize_tool", {"text_column": text_column}, summary)
            return summary

        unigrams_list = []
        for val in df[text_column]:
            if pd.isna(val) or not str(val).strip():
                unigrams_list.append([])
            else:
                text_lower = str(val).lower()
                tokens = nltk.word_tokenize(text_lower)
                unigrams_list.append(tokens)

        session.dataframe["unigrams"] = unigrams_list

        total_tokens = sum(len(toks) for toks in unigrams_list)
        first_doc_preview = unigrams_list[0][:10] if unigrams_list else []

        result_id = session.next_result_id("tokenize")
        summary = {
            "result_id": result_id,
            "n_documents": len(df),
            "total_tokens": total_tokens,
            "first_doc_preview": first_doc_preview
        }

        session.store_result("tokenize_tool", {"text_column": text_column}, summary)
        return summary

    @tool
    def list_files_tool(subdirectory: str = "") -> Dict[str, Any]:
        """List files and directories within the repository or a specified subdirectory.

        Args:
            subdirectory: Relative subdirectory path within the repository root.

        Returns:
            Dict containing result_id, directories, and files.
        """
        repo_root = Path.cwd().resolve()

        if subdirectory:
            target_path = (repo_root / subdirectory).resolve()
        else:
            target_path = repo_root

        # Security check: path traversal prevention
        try:
            target_path.relative_to(repo_root)
        except ValueError:
            result_id = session.next_result_id("list_files")
            summary = {
                "result_id": result_id,
                "error": "Access denied: target path is outside repository root."
            }
            session.store_result("list_files_tool", {"subdirectory": subdirectory}, summary)
            return summary

        if not target_path.exists() or not target_path.is_dir():
            result_id = session.next_result_id("list_files")
            summary = {
                "result_id": result_id,
                "error": f"Path '{subdirectory}' does not exist or is not a directory."
            }
            session.store_result("list_files_tool", {"subdirectory": subdirectory}, summary)
            return summary

        directories = []
        files = []
        for entry in os.scandir(target_path):
            if entry.is_dir():
                directories.append(entry.name)
            elif entry.is_file():
                files.append(entry.name)

        directories.sort()
        files.sort()

        result_id = session.next_result_id("list_files")
        summary = {
            "result_id": result_id,
            "directories": directories,
            "files": files
        }

        session.store_result("list_files_tool", {"subdirectory": subdirectory}, summary)
        return summary

    return [
        check_missing_tool,
        check_duplicates_tool,
        sample_data_tool,
        describe_data_tool,
        inspect_data_tool,
        tokenize_tool,
        list_files_tool
    ]
