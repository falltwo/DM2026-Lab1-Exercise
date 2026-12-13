import pytest
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_data import make_tools

def test_check_missing_tool():
    session = SessionState()

    # Load premade load_dataset_tool
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    # Load student tools_data tools
    tools = make_tools(session)
    check_missing_tool = next(t for t in tools if t.name == "check_missing_tool")

    # Load sample fixture dataset
    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    # Run check_missing_tool
    res = check_missing_tool.invoke({"text_column": "text"})

    # Assertions based on known answer #2 in TEST_FIXTURE.md
    assert "result_id" in res
    assert res["missing_count"] == 1
    assert res["missing_indices"] == [7]

def test_check_duplicates_tool_without_drop():
    session = SessionState()

    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    tools = make_tools(session)
    check_duplicates_tool = next(t for t in tools if t.name == "check_duplicates_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    res = check_duplicates_tool.invoke({"drop": False, "text_column": "text"})

    assert "result_id" in res
    assert res["duplicate_count"] == 1
    assert len(session.dataframe) == 8

def test_check_duplicates_tool_with_drop():
    session = SessionState()

    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    tools = make_tools(session)
    check_duplicates_tool = next(t for t in tools if t.name == "check_duplicates_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    res = check_duplicates_tool.invoke({"drop": True, "text_column": "text"})

    assert "result_id" in res
    assert res["remaining_rows"] == 6
    assert len(session.dataframe) == 6
    assert not (session.dataframe["text"] == "always gamma delta").any()

def test_sample_data_tool_default_behavior():
    session = SessionState()

    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    tools = make_tools(session)
    sample_data_tool = next(t for t in tools if t.name == "sample_data_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    res = sample_data_tool.invoke({"n": 4, "random_state": 42})

    assert "result_id" in res
    assert res["sampled_indices_preview"] == [1, 5, 0, 7]
    assert res["sample_size"] == 4
    assert len(session.dataframe) == 8
    assert "sampled_dataframe" in session.artifacts
    assert session.artifacts["sampled_indices"] == [1, 5, 0, 7]

def test_sample_data_tool_with_replace():
    session = SessionState()

    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    tools = make_tools(session)
    sample_data_tool = next(t for t in tools if t.name == "sample_data_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    res = sample_data_tool.invoke({"n": 4, "random_state": 42, "replace_session_dataframe": True})

    assert "result_id" in res
    assert len(session.dataframe) == 4
    assert session.dataframe.index.tolist() == [1, 5, 0, 7]

def test_describe_data_tool():
    session = SessionState()

    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    tools = make_tools(session)
    describe_data_tool = next(t for t in tools if t.name == "describe_data_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    res = describe_data_tool.invoke({})

    # Check result_id presence
    assert "result_id" in res
    result_id = res["result_id"]

    # Check full_report per-document character lengths
    full_report = session.results_store[result_id]["full_report"]
    expected_lengths = [29, 23, 17, 30, 24, 18, 18, 0]
    assert full_report["text_length"].tolist() == expected_lengths

    # Overall stats checks
    overall = res["overall_stats"]
    assert overall["count"] == 8
    assert overall["mean"] == pytest.approx(19.875, abs=1e-3)
    assert overall["std"] == pytest.approx(9.4330, abs=1e-3)
    assert overall["50%"] == pytest.approx(20.5, abs=1e-3)

    # Per-category stats checks (using per_category_stats key)
    per_cat = res["per_category_stats"]
    assert per_cat["catA"]["mean"] == pytest.approx(17.25, abs=1e-3)
    assert per_cat["catB"]["mean"] == pytest.approx(22.5, abs=1e-3)
    assert per_cat["catB"]["std"] == pytest.approx(5.7446, abs=1e-3)

    # Check pending_figure is set
    assert session.pending_figure is not None

def test_inspect_data_tool():
    session = SessionState()

    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    tools = make_tools(session)
    inspect_data_tool = next(t for t in tools if t.name == "inspect_data_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    # Call with n=3
    res = inspect_data_tool.invoke({"n": 3})

    assert "result_id" in res
    assert len(res["preview"]) == 3
    assert res["total_rows"] == 8
    assert res["total_columns"] == 3
    assert set(res["columns"]) == {"text", "category_name", "category"}
    assert len(session.dataframe) == 8

    # Check string truncation behavior with a 200-character text string in row 0
    long_text = "a" * 200
    session.dataframe.loc[0, "text"] = long_text

    res_long = inspect_data_tool.invoke({"n": 3})
    result_id_long = res_long["result_id"]

    truncated_val = res_long["preview"][0]["text"]
    assert len(truncated_val) == 120
    assert truncated_val.endswith("...")

    full_report_df = session.results_store[result_id_long]["full_report"]
    assert len(full_report_df.loc[0, "text"]) == 200
