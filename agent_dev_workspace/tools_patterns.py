from typing import Dict, Any, List, Optional, Literal
import os
import tempfile
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from langchain_core.tools import tool

# PAMI imports
from PAMI.extras.convert import DF2DB
from PAMI.frequentPattern.basic import FPGrowth
from PAMI.frequentPattern.topk import FAE
from PAMI.frequentPattern.maximal import MaxFPGrowth

# Note: PAMI's DF2DB writes transactional database files using Python's default system encoding (e.g. cp950/cp1252),
# while PAMI algorithm readers open files with UTF-8 encoding. This tool requires the running Python environment
# to run in UTF-8 mode (e.g. PYTHONUTF8=1) so that transactional DB files are written and read consistently.

def make_tools(session) -> List[Any]:
    """Factory function to instantiate pattern mining tools with access to shared session state."""

    @tool
    def mine_patterns_tool(
        category_name: str,
        filtering_method: Literal["variance", "tfidf", "term_frequency"],
        algorithm: Literal["fpgrowth", "topk", "maxfpgrowth"] = "fpgrowth",
        min_sup: Optional[int] = None,
        k: Optional[int] = None
    ) -> Dict[str, Any]:
        """Mine frequent itemsets/patterns for a specific category using specified vocabulary filter and PAMI algorithm.

        Args:
            category_name: Category to mine documents from.
            filtering_method: Vocabulary filtering approach ('variance', 'tfidf', or 'term_frequency').
            algorithm: PAMI mining algorithm ('fpgrowth', 'topk', or 'maxfpgrowth'). Default 'fpgrowth'.
            min_sup: Minimum support threshold (required for 'fpgrowth' and 'maxfpgrowth').
            k: Top-k count (required for 'topk').

        Returns:
            Dict containing result_id, category_name, filtering_method, algorithm, total_patterns, and top_patterns.
        """
        if session.dataframe is None or session.dataframe.empty:
            result_id = session.next_result_id("mine_patterns")
            summary = {
                "result_id": result_id,
                "error": "No dataframe loaded in session."
            }
            session.store_result("mine_patterns_tool", {"category_name": category_name}, summary)
            return summary

        cat_col = "category_name" if "category_name" in session.dataframe.columns else "category"
        if cat_col not in session.dataframe.columns:
            result_id = session.next_result_id("mine_patterns")
            summary = {
                "result_id": result_id,
                "error": f"Category column '{cat_col}' not found in dataset."
            }
            session.store_result("mine_patterns_tool", {"category_name": category_name}, summary)
            return summary

        # Parameter validation per spec (no hidden defaults for required algorithm parameters)
        if algorithm in ("fpgrowth", "maxfpgrowth") and min_sup is None:
            result_id = session.next_result_id("mine_patterns")
            summary = {
                "result_id": result_id,
                "error": f"Parameter 'min_sup' is required for algorithm '{algorithm}'."
            }
            session.store_result("mine_patterns_tool", {"category_name": category_name, "algorithm": algorithm}, summary)
            return summary

        if algorithm == "topk" and k is None:
            result_id = session.next_result_id("mine_patterns")
            summary = {
                "result_id": result_id,
                "error": "Parameter 'k' is required for algorithm 'topk'."
            }
            session.store_result("mine_patterns_tool", {"category_name": category_name, "algorithm": algorithm}, summary)
            return summary

        # 1. Filter dataframe to requested category
        cat_df = session.dataframe[session.dataframe[cat_col] == category_name].copy()
        if cat_df.empty:
            result_id = session.next_result_id("mine_patterns")
            summary = {
                "result_id": result_id,
                "error": f"No documents found for category '{category_name}'."
            }
            session.store_result("mine_patterns_tool", {"category_name": category_name}, summary)
            return summary

        # Clean text
        text_series = cat_df["text"].fillna("").astype(str)
        non_empty_texts = text_series[text_series.str.strip() != ""].tolist()

        if not non_empty_texts:
            result_id = session.next_result_id("mine_patterns")
            summary = {
                "result_id": result_id,
                "category_name": category_name,
                "total_patterns": 0,
                "top_patterns": [],
                "note": "No non-empty text documents found in category."
            }
            session.store_result("mine_patterns_tool", {"category_name": category_name}, summary)
            return summary

        # Build fresh, category-local DTM with English stop words
        vectorizer = CountVectorizer(stop_words="english")
        try:
            X_cat = vectorizer.fit_transform(non_empty_texts)
        except ValueError:
            # All words were stop words or empty
            result_id = session.next_result_id("mine_patterns")
            summary = {
                "result_id": result_id,
                "category_name": category_name,
                "total_patterns": 0,
                "top_patterns": [],
                "note": "no terms survived stopword removal"
            }
            session.store_result("mine_patterns_tool", {"category_name": category_name}, summary)
            return summary

        feature_names = np.array(vectorizer.get_feature_names_out())
        n_docs, n_terms = X_cat.shape

        if n_terms == 0:
            result_id = session.next_result_id("mine_patterns")
            summary = {
                "result_id": result_id,
                "category_name": category_name,
                "total_patterns": 0,
                "top_patterns": [],
                "note": "no terms survived filtering"
            }
            session.store_result("mine_patterns_tool", {"category_name": category_name}, summary)
            return summary

        # 2. Compute filtering metrics and inclusive percentile boundaries (>= and <=)
        if filtering_method == "variance":
            mean = np.ravel(X_cat.mean(axis=0))
            X_sq = X_cat.copy()
            X_sq.data = X_sq.data ** 2
            mean_sq = np.ravel(X_sq.mean(axis=0))
            scores = mean_sq - (mean ** 2)
            p_low, p_high = np.percentile(scores, 5), np.percentile(scores, 95)
            mask = (scores >= p_low) & (scores <= p_high)
        elif filtering_method == "term_frequency":
            scores = np.ravel(X_cat.sum(axis=0))
            p_low, p_high = np.percentile(scores, 5), np.percentile(scores, 95)
            mask = (scores >= p_low) & (scores <= p_high)
        elif filtering_method == "tfidf":
            tfidf_trans = TfidfTransformer()
            X_tfidf = tfidf_trans.fit_transform(X_cat)
            scores = np.ravel(X_tfidf.mean(axis=0))
            p_low = np.percentile(scores, 20)
            mask = scores >= p_low
        else:
            result_id = session.next_result_id("mine_patterns")
            summary = {
                "result_id": result_id,
                "error": f"Invalid filtering_method '{filtering_method}'."
            }
            session.store_result("mine_patterns_tool", {"category_name": category_name}, summary)
            return summary

        kept_indices = np.where(mask)[0]
        if len(kept_indices) == 0:
            result_id = session.next_result_id("mine_patterns")
            summary = {
                "result_id": result_id,
                "category_name": category_name,
                "filtering_method": filtering_method,
                "total_patterns": 0,
                "top_patterns": [],
                "note": "no terms survived filtering"
            }
            session.store_result("mine_patterns_tool", {"category_name": category_name}, summary)
            return summary

        kept_features = feature_names[kept_indices]
        X_filtered = X_cat[:, kept_indices]

        # 3. Create DataFrame of filtered counts (dense) for DF2DB conversion
        df_filtered = pd.DataFrame(X_filtered.toarray(), columns=kept_features)

        # 4. Use tempfile context manager for isolated DB file
        with tempfile.TemporaryDirectory() as temp_dir:
            db_file = os.path.join(temp_dir, "temp_db.txt")

            # Convert DF to transactional database text file using PAMI's correct signature
            conv = DF2DB.DF2DB(df_filtered)
            conv.convert2TransactionalDatabase(db_file, '>=', 1)

            # Mine patterns based on requested algorithm
            if algorithm == "fpgrowth":
                miner = FPGrowth.FPGrowth(iFile=db_file, minSup=min_sup, sep="\t")
            elif algorithm == "topk":
                miner = FAE.FAE(iFile=db_file, k=k, sep="\t")
            elif algorithm == "maxfpgrowth":
                miner = MaxFPGrowth.MaxFPGrowth(iFile=db_file, minSup=min_sup, sep="\t")
            else:
                result_id = session.next_result_id("mine_patterns")
                summary = {
                    "result_id": result_id,
                    "error": f"Invalid algorithm '{algorithm}'."
                }
                session.store_result("mine_patterns_tool", {"category_name": category_name}, summary)
                return summary

            miner.mine()

            # Retrieve patterns directly as DataFrame from PAMI miner
            df_patterns = miner.getPatternsAsDataFrame()

            patterns = []
            if df_patterns is not None and not df_patterns.empty:
                # Expected columns in PAMI output DataFrame: "Patterns" (or "itemsets") and "Support" (or "frequency")
                pat_col = "Patterns" if "Patterns" in df_patterns.columns else df_patterns.columns[0]
                sup_col = "Support" if "Support" in df_patterns.columns else df_patterns.columns[1]

                for _, row in df_patterns.iterrows():
                    pat_str = str(row[pat_col])
                    sup_val = row[sup_col]
                    if isinstance(sup_val, (np.floating, float)) and float(sup_val).is_integer():
                        sup_val = int(sup_val)
                    elif isinstance(sup_val, (np.integer, int)):
                        sup_val = int(sup_val)

                    # Use .split() with no arguments to split multi-term patterns by whitespace (spaces or tabs)
                    pattern_items = pat_str.strip().split()
                    patterns.append({
                        "pattern": pattern_items,
                        "support": sup_val
                    })

        # Sort patterns by support descending
        patterns.sort(key=lambda x: x["support"] if isinstance(x["support"], (int, float)) else 0, reverse=True)

        # Store full pattern list in session.artifacts
        artifact_key = f"patterns_{category_name}_{filtering_method}_{algorithm}"
        session.artifacts[artifact_key] = patterns

        top_patterns = patterns[:20]

        result_id = session.next_result_id("mine_patterns")
        summary = {
            "result_id": result_id,
            "category_name": category_name,
            "filtering_method": filtering_method,
            "algorithm": algorithm,
            "total_patterns": len(patterns),
            "top_patterns": top_patterns
        }

        session.store_result(
            "mine_patterns_tool",
            {
                "category_name": category_name,
                "filtering_method": filtering_method,
                "algorithm": algorithm,
                "min_sup": min_sup,
                "k": k
            },
            summary,
            full_report=pd.DataFrame(patterns) if patterns else pd.DataFrame(columns=["pattern", "support"])
        )
        return summary

    return [mine_patterns_tool]
