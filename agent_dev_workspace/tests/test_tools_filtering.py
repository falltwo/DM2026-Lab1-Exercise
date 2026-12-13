import pytest
import pandas as pd
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_dtm import make_tools as make_dtm_tools
from tools_filtering import make_tools as make_filtering_tools

def test_variance_filter_tool():
    session = SessionState()

    # Load premade load_dataset_tool
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    # Load tools_dtm and tools_filtering using distinct aliases
    dtm_tools = make_dtm_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")

    filtering_tools = make_filtering_tools(session)
    variance_filter_tool = next(t for t in filtering_tools if t.name == "variance_filter_tool")

    # Load dataset
    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    # Build DTM to populate session.feature_matrix and session.feature_names
    build_dtm_tool.invoke({})

    # Run variance_filter_tool with threshold=0.15
    res = variance_filter_tool.invoke({"threshold": 0.15})

    assert "result_id" in res
    result_id = res["result_id"]

    # Verify full_report from session.results_store
    full_report = session.results_store[result_id]["full_report"]
    assert isinstance(full_report, pd.DataFrame)
    
    # Check column names: 1st column term, 2nd column variance
    assert full_report.columns[0] == "term"
    assert full_report.columns[1] == "variance"

    # Check sorting: variances strictly non-increasing (sorted largest to smallest)
    variances_col = full_report["variance"].tolist()
    assert variances_col == sorted(variances_col, reverse=True)

    # Convert full_report to dict mapping term -> variance for numeric checking
    term_variances = dict(zip(full_report["term"], full_report["variance"]))

    # Known answer #5 numeric checks with pytest.approx
    expected_variances = {
        "alpha": 1.1875,
        "always": 0.109375,
        "beta": 0.234375,
        "delta": 0.25,
        "gamma": 1.109375
    }

    for term, exp_var in expected_variances.items():
        assert term in term_variances
        assert term_variances[term] == pytest.approx(exp_var, abs=1e-3)

    # Check filtering at threshold=0.15: retains 4 terms, removes only "always"
    assert res["retained_terms_count"] == 4
    assert res["dropped_terms_count"] == 1
    assert "always" not in res["retained_terms_preview"]
    assert set(res["retained_terms_preview"]) == {"alpha", "beta", "delta", "gamma"}


def test_pearson_filter_tool():
    session = SessionState()

    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    dtm_tools = make_dtm_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")

    filtering_tools = make_filtering_tools(session)
    pearson_filter_tool = next(t for t in filtering_tools if t.name == "pearson_filter_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })
    build_dtm_tool.invoke({})

    res = pearson_filter_tool.invoke({"target_class": "catB"})

    assert "result_id" in res
    result_id = res["result_id"]

    full_report = session.results_store[result_id]["full_report"]
    assert isinstance(full_report, pd.DataFrame)
    assert full_report.columns[0] == "term"
    assert full_report.columns[1] == "pearson_r"

    # Check sorting by absolute value descending, delta first (|1.0000| is highest)
    assert full_report.iloc[0]["term"] == "delta"
    abs_values = full_report["pearson_r"].abs().tolist()
    assert abs_values == sorted(abs_values, reverse=True)

    # Known answer #6 numeric checks for Pearson
    term_pearson = dict(zip(full_report["term"], full_report["pearson_r"]))
    expected_pearson = {
        "alpha": -0.6882,
        "always": 0.3780,
        "beta": -0.7746,
        "delta": 1.0000,
        "gamma": 0.8307
    }

    for term, exp_r in expected_pearson.items():
        assert term in term_pearson
        assert term_pearson[term] == pytest.approx(exp_r, abs=1e-3)


def test_spearman_filter_tool():
    session = SessionState()

    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    dtm_tools = make_dtm_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")

    filtering_tools = make_filtering_tools(session)
    spearman_filter_tool = next(t for t in filtering_tools if t.name == "spearman_filter_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })
    build_dtm_tool.invoke({})

    res = spearman_filter_tool.invoke({"target_class": "catB"})

    assert "result_id" in res
    result_id = res["result_id"]

    full_report = session.results_store[result_id]["full_report"]
    assert isinstance(full_report, pd.DataFrame)
    assert full_report.columns[0] == "term"
    assert full_report.columns[1] == "spearman_r"

    # Check sorting by absolute value descending, delta first (|1.0000| is highest)
    assert full_report.iloc[0]["term"] == "delta"
    abs_values = full_report["spearman_r"].abs().tolist()
    assert abs_values == sorted(abs_values, reverse=True)

    # Known answer #6 numeric checks for Spearman
    term_spearman = dict(zip(full_report["term"], full_report["spearman_r"]))
    expected_spearman = {
        "alpha": -0.7500,
        "always": 0.3780,
        "beta": -0.7746,
        "delta": 1.0000,
        "gamma": 0.9363
    }

    for term, exp_r in expected_spearman.items():
        assert term in term_spearman
        assert term_spearman[term] == pytest.approx(exp_r, abs=1e-3)
