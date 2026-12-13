import pytest
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_dtm import make_tools


def test_build_dtm_tool_fixture():
    session = SessionState()
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    dtm_tools = make_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")

    res = build_dtm_tool.invoke({"text_column": "text"})

    assert res["n_documents"] == 8
    assert res["n_terms"] == 5
    assert res["non_zero"] == 21
    assert res["total_elements"] == 40
    assert res["sparsity_pct"] == pytest.approx(47.5, abs=1e-3)
    assert session.feature_names == ["alpha", "always", "beta", "delta", "gamma"]


def test_term_frequency_tool_fixture():
    session = SessionState()
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    dtm_tools = make_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")
    term_frequency_tool = next(t for t in dtm_tools if t.name == "term_frequency_tool")

    build_dtm_tool.invoke({"text_column": "text"})
    res = term_frequency_tool.invoke({})

    assert res["total_terms"] == 5
    freq_map = {item["term"]: item["frequency"] for item in res["term_frequencies"]}

    expected_freqs = {
        "alpha": 6,
        "always": 7,
        "beta": 3,
        "delta": 4,
        "gamma": 7,
    }

    assert freq_map == expected_freqs


def test_dtm_heatmap_tool_fixture():
    session = SessionState()
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    dtm_tools = make_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")
    dtm_heatmap_tool = next(t for t in dtm_tools if t.name == "dtm_heatmap_tool")

    build_dtm_tool.invoke({"text_column": "text"})

    # Case 1: Defaults (Full 8x5 matrix)
    res1 = dtm_heatmap_tool.invoke({})
    assert "result_id" in res1
    assert session.pending_figure is not None
    assert res1["n_documents_sliced"] == 8
    assert res1["n_terms_sliced"] == 5
    assert res1["term_labels"] == ["alpha", "always", "beta", "delta", "gamma"]
    assert res1["sliced_matrix"][0] == [3, 1, 1, 0, 0]
    assert res1["sliced_matrix"][7] == [0, 0, 0, 0, 0]

    # Case 2: Sliced 3x2 corner (n_terms=2, n_documents=3)
    res2 = dtm_heatmap_tool.invoke({"n_terms": 2, "n_documents": 3})
    assert res2["n_documents_sliced"] == 3
    assert res2["n_terms_sliced"] == 2
    assert res2["sliced_matrix"] == [[3, 1], [2, 1], [1, 1]]
