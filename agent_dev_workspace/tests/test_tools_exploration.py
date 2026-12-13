import pytest
import numpy as np
import matplotlib.pyplot as plt
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_dtm import make_tools as make_dtm_tools
from tools_exploration import make_tools as make_exploration_tools

def test_feature_correlation_matrix_tool():
    session = SessionState()

    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    dtm_tools = make_dtm_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")

    exploration_tools = make_exploration_tools(session)
    feature_corr_tool = next(t for t in exploration_tools if t.name == "feature_correlation_matrix_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })
    build_dtm_tool.invoke({})

    res = feature_corr_tool.invoke({})

    assert "result_id" in res
    assert "terms" in res
    assert "correlation_matrix" in res

    # Known answer #19: top terms by variance order: alpha, gamma, delta, beta, always
    expected_terms = ["alpha", "gamma", "delta", "beta", "always"]
    assert res["terms"] == expected_terms

    corr_matrix = np.array(res["correlation_matrix"])
    term_to_idx = {term: idx for idx, term in enumerate(res["terms"])}

    # Diagonal is all 1.0
    for i in range(len(expected_terms)):
        assert corr_matrix[i, i] == pytest.approx(1.0, abs=1e-3)

    # Key pairwise correlation checks from known answer #19
    alpha_idx = term_to_idx["alpha"]
    beta_idx = term_to_idx["beta"]
    gamma_idx = term_to_idx["gamma"]
    delta_idx = term_to_idx["delta"]

    assert corr_matrix[alpha_idx, beta_idx] == pytest.approx(0.8885, abs=1e-3)
    assert corr_matrix[gamma_idx, delta_idx] == pytest.approx(0.8307, abs=1e-3)

    # Check pending_figure is set
    assert session.pending_figure is not None
    assert isinstance(session.pending_figure, plt.Figure)


def test_cosine_similarity_tool():
    session = SessionState()

    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    dtm_tools = make_dtm_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")

    exploration_tools = make_exploration_tools(session)
    cosine_sim_tool = next(t for t in exploration_tools if t.name == "cosine_similarity_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })
    build_dtm_tool.invoke({})

    # Known answer #16 index pair checks
    res_0_1 = cosine_sim_tool.invoke({"doc_index_a": 0, "doc_index_b": 1})
    assert "result_id" in res_0_1
    assert res_0_1["cosine_similarity"] == pytest.approx(0.9847, abs=1e-3)

    res_0_3 = cosine_sim_tool.invoke({"doc_index_a": 0, "doc_index_b": 3})
    assert "result_id" in res_0_3
    assert res_0_3["cosine_similarity"] == pytest.approx(0.0909, abs=1e-3)

    res_3_4 = cosine_sim_tool.invoke({"doc_index_a": 3, "doc_index_b": 4})
    assert "result_id" in res_3_4
    assert res_3_4["cosine_similarity"] == pytest.approx(0.9847, abs=1e-3)

    # Zero vector edge case (row 7 is empty text)
    res_0_7 = cosine_sim_tool.invoke({"doc_index_a": 0, "doc_index_b": 7})
    assert "result_id" in res_0_7
    assert res_0_7["cosine_similarity"] == 0.0
    assert not np.isnan(res_0_7["cosine_similarity"])

    # New-text interface check: pass exact text of document 0 as text_a and compare with doc_index_b=0
    res_text = cosine_sim_tool.invoke({
        "text_a": "always alpha alpha alpha beta",
        "doc_index_b": 0
    })
    assert "result_id" in res_text
    assert res_text["cosine_similarity"] == pytest.approx(1.0, abs=1e-3)
