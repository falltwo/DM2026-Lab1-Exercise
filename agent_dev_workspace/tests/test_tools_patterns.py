import pytest
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_patterns import make_tools as make_patterns_tools

def test_mine_patterns_tool_variance_no_terms():
    session = SessionState()

    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    patterns_tools = make_patterns_tools(session)
    mine_patterns_tool = next(t for t in patterns_tools if t.name == "mine_patterns_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    # Group 1: Known answer #17 variance filtering keeps 0 terms for both categories
    res = mine_patterns_tool.invoke({
        "category_name": "catA",
        "filtering_method": "variance",
        "algorithm": "fpgrowth",
        "min_sup": 1
    })

    assert "result_id" in res
    assert "error" not in res
    assert res["total_patterns"] == 0
    assert res["top_patterns"] == []
    assert "note" in res
    assert "no terms survived" in res["note"]


def test_mine_patterns_tool_tfidf_fpgrowth():
    session = SessionState()

    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    patterns_tools = make_patterns_tools(session)
    mine_patterns_tool = next(t for t in patterns_tools if t.name == "mine_patterns_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    # Group 2a: catA with tfidf + fpgrowth, min_sup=1 -> mines {alpha} support 3
    res_a1 = mine_patterns_tool.invoke({
        "category_name": "catA",
        "filtering_method": "tfidf",
        "algorithm": "fpgrowth",
        "min_sup": 1
    })
    assert "result_id" in res_a1
    assert "error" not in res_a1
    assert res_a1["total_patterns"] == 1
    assert res_a1["top_patterns"][0]["pattern"] == ["alpha"]
    assert res_a1["top_patterns"][0]["support"] == 3

    # Group 2b: catA with tfidf + fpgrowth, min_sup=4 -> mines 0 patterns
    res_a4 = mine_patterns_tool.invoke({
        "category_name": "catA",
        "filtering_method": "tfidf",
        "algorithm": "fpgrowth",
        "min_sup": 4
    })
    assert "result_id" in res_a4
    assert "error" not in res_a4
    assert res_a4["total_patterns"] == 0
    assert res_a4["top_patterns"] == []

    # Group 2c: catB with tfidf + fpgrowth, min_sup=1 -> mines {gamma} support 4
    res_b = mine_patterns_tool.invoke({
        "category_name": "catB",
        "filtering_method": "tfidf",
        "algorithm": "fpgrowth",
        "min_sup": 1
    })
    assert "result_id" in res_b
    assert "error" not in res_b
    assert res_b["total_patterns"] == 1
    assert res_b["top_patterns"][0]["pattern"] == ["gamma"]
    assert res_b["top_patterns"][0]["support"] == 4


def test_mine_patterns_tool_tfidf_topk():
    session = SessionState()

    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    patterns_tools = make_patterns_tools(session)
    mine_patterns_tool = next(t for t in patterns_tools if t.name == "mine_patterns_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    # Group 3: Known answer #20 tfidf + topk (k=1) -> catA and catB each return exactly 1 pattern
    res_a = mine_patterns_tool.invoke({
        "category_name": "catA",
        "filtering_method": "tfidf",
        "algorithm": "topk",
        "k": 1
    })
    assert "result_id" in res_a
    assert "error" not in res_a
    assert res_a["total_patterns"] == 1
    assert res_a["top_patterns"][0]["pattern"] == ["alpha"]

    res_b = mine_patterns_tool.invoke({
        "category_name": "catB",
        "filtering_method": "tfidf",
        "algorithm": "topk",
        "k": 1
    })
    assert "result_id" in res_b
    assert "error" not in res_b
    assert res_b["total_patterns"] == 1
    assert res_b["top_patterns"][0]["pattern"] == ["gamma"]


def test_mine_patterns_tool_tfidf_maxfpgrowth():
    session = SessionState()

    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    patterns_tools = make_patterns_tools(session)
    mine_patterns_tool = next(t for t in patterns_tools if t.name == "mine_patterns_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    # Group 4: Known answer #20 maxfpgrowth -> returns 0 patterns, summary has no error
    res = mine_patterns_tool.invoke({
        "category_name": "catA",
        "filtering_method": "tfidf",
        "algorithm": "maxfpgrowth",
        "min_sup": 1
    })

    assert "result_id" in res
    assert "error" not in res
    assert res["total_patterns"] == 0
    assert res["top_patterns"] == []


def test_mine_patterns_tool_missing_min_sup_error():
    session = SessionState()

    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    patterns_tools = make_patterns_tools(session)
    mine_patterns_tool = next(t for t in patterns_tools if t.name == "mine_patterns_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    # Group 5: Calling fpgrowth without min_sup returns error summary
    res = mine_patterns_tool.invoke({
        "category_name": "catA",
        "filtering_method": "tfidf",
        "algorithm": "fpgrowth"
    })

    assert "result_id" in res
    assert "error" in res
    assert "min_sup" in res["error"]
