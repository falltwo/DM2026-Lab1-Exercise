import pytest
import numpy as np
import matplotlib.pyplot as plt
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_data import make_tools as make_data_tools
from tools_dtm import make_tools as make_dtm_tools
from tools_reduction import make_tools as make_reduction_tools

def test_reduce_dimensions_tool_pca():
    session = SessionState()

    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    dtm_tools = make_dtm_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")

    reduction_tools = make_reduction_tools(session)
    reduce_dim_tool = next(t for t in reduction_tools if t.name == "reduce_dimensions_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })
    build_dtm_tool.invoke({})

    res = reduce_dim_tool.invoke({"method": "pca"})

    assert "result_id" in res
    result_id = res["result_id"]
    assert "explained_variance_ratio" in res

    # Known answer #7 explained variance ratio check
    exp_var = res["explained_variance_ratio"]
    assert exp_var[0] == pytest.approx(0.7532, abs=1e-3)
    assert exp_var[1] == pytest.approx(0.1965, abs=1e-3)

    # Full report coordinates check
    full_report = session.results_store[result_id]["full_report"]
    coords = full_report[["dim1", "dim2"]].values

    # Known answer #7 PCA coordinates (allowing for sign flips per component)
    expected_pca = np.array([
        [2.3669, 0.8871],
        [1.7039, 0.2642],
        [1.0408, -0.3587],
        [-2.0759, 1.0129],
        [-1.4554, 0.3405],
        [-0.8349, -0.3319],
        [-0.8349, -0.3319],
        [0.0894, -1.4822]
    ])

    # Assert absolute values or sign-adjusted components match pytest.approx
    for col in range(2):
        col_matches_direct = np.allclose(coords[:, col], expected_pca[:, col], atol=1e-3)
        col_matches_flipped = np.allclose(coords[:, col], -expected_pca[:, col], atol=1e-3)
        assert col_matches_direct or col_matches_flipped

    # Confirm plot figure is set
    assert session.pending_figure is not None
    assert isinstance(session.pending_figure, plt.Figure)


def test_reduce_dimensions_tool_umap():
    session = SessionState()

    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    dtm_tools = make_dtm_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")

    reduction_tools = make_reduction_tools(session)
    reduce_dim_tool = next(t for t in reduction_tools if t.name == "reduce_dimensions_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })
    build_dtm_tool.invoke({})

    res = reduce_dim_tool.invoke({
        "method": "umap",
        "n_neighbors": 3,
        "random_state": 42
    })

    assert "result_id" in res
    result_id = res["result_id"]

    full_report = session.results_store[result_id]["full_report"]
    coords = full_report[["dim1", "dim2"]].values

    # Known answer #9 UMAP coordinates
    expected_umap = np.array([
        [6.6811, -6.8218],
        [6.9907, -7.2245],
        [7.7022, -7.3712],
        [10.2228, -6.2310],
        [9.8759, -5.6537],
        [9.3831, -6.5748],
        [9.2153, -5.8297],
        [8.5860, -7.2622]
    ])

    assert np.allclose(coords, expected_umap, atol=1e-2)

    # Confirm plot figure is set
    assert session.pending_figure is not None
    assert isinstance(session.pending_figure, plt.Figure)


def test_reduce_dimensions_tool_tsne():
    session = SessionState()

    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    dtm_tools = make_dtm_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")

    reduction_tools = make_reduction_tools(session)
    reduce_dim_tool = next(t for t in reduction_tools if t.name == "reduce_dimensions_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })
    build_dtm_tool.invoke({})

    # Run 1
    res1 = reduce_dim_tool.invoke({
        "method": "tsne",
        "perplexity": 2,
        "random_state": 42
    })
    assert "result_id" in res1
    full_report1 = session.results_store[res1["result_id"]]["full_report"]
    coords1 = full_report1[["dim1", "dim2"]].values

    # Run 2 (repeatability check)
    res2 = reduce_dim_tool.invoke({
        "method": "tsne",
        "perplexity": 2,
        "random_state": 42
    })
    assert "result_id" in res2
    full_report2 = session.results_store[res2["result_id"]]["full_report"]
    coords2 = full_report2[["dim1", "dim2"]].values

    # 1. Check exact repeatability with identical random_state
    assert np.allclose(coords1, coords2, atol=1e-4)

    # 2. Check identical rows 5 and 6 produce identical coordinates
    assert np.allclose(coords1[5], coords1[6], atol=1e-4)

    # Confirm plot figure is set
    assert session.pending_figure is not None
    assert isinstance(session.pending_figure, plt.Figure)


def test_binarize_labels_tool_normal():
    session = SessionState()

    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    dtm_tools = make_dtm_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")

    reduction_tools = make_reduction_tools(session)
    binarize_tool = next(t for t in reduction_tools if t.name == "binarize_labels_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })
    build_dtm_tool.invoke({})

    res = binarize_tool.invoke({})

    assert "result_id" in res
    assert res["classes"] == ["catA", "catB"]
    assert res["n_columns"] == 2
    assert res["dataframe_updated"] is True

    # Check session.artifacts["binarized_labels"]
    bin_df = session.artifacts["binarized_labels"]
    assert bin_df.shape == (8, 2)
    assert bin_df.iloc[0].tolist() == [1, 0]
    assert bin_df.iloc[3].tolist() == [0, 1]

    # Every row sums to 1
    assert (bin_df.sum(axis=1) == 1).all()

    # Check session.dataframe["bin_category"] elements are integers (not bool, float, etc.)
    bin_category = session.dataframe["bin_category"]
    assert len(bin_category) == 8
    for vec in bin_category:
        assert isinstance(vec, list)
        for val in vec:
            assert type(val) is int


def test_binarize_labels_tool_length_mismatch():
    session = SessionState()

    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    dtm_tools = make_dtm_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")

    data_tools = make_data_tools(session)
    sample_data_tool = next(t for t in data_tools if t.name == "sample_data_tool")

    reduction_tools = make_reduction_tools(session)
    binarize_tool = next(t for t in reduction_tools if t.name == "binarize_labels_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })
    build_dtm_tool.invoke({})

    # Shrink session.dataframe to 4 rows using sample_data_tool with replace_session_dataframe=True
    sample_data_tool.invoke({
        "n": 4,
        "replace_session_dataframe": True,
        "random_state": 42
    })
    assert len(session.dataframe) == 4

    res = binarize_tool.invoke({})

    assert "result_id" in res
    assert res["dataframe_updated"] is False
    assert "note" in res
    assert "row count mismatch" in res["note"]
