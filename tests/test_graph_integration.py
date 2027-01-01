import pandas as pd
import pytest

import graph.nodes as nodes
import graph.workflow as workflow_module
from graph.routing import route_after_aggregation, route_after_approval
from graph.state import merge_incidents


@pytest.mark.parametrize(
    "updates, expected",
    [
        ([{"source": "schema"}], [{"source": "schema"}]),
        (
            [{"source": "schema"}, {"source": "schema"}],
            [{"source": "schema"}],
        ),
    ],
)
def test_incident_reducer_merges_and_deduplicates_exact_updates(
    updates,
    expected,
):
    assert merge_incidents([], updates) == expected


def test_incident_reducer_preserves_distinct_parallel_findings():
    updates = [
        [{"source": "schema", "issue": "missing_column"}],
        [{"source": "quality", "issue": "missing_values"}],
        [{"source": "drift", "issue": "distribution_drift"}],
        [
            {
                "source": "anomaly_detection",
                "issue": "unusual_record",
                "row_position": 3,
                "row_index": 1,
            }
        ],
    ]

    merged = []
    for update in updates:
        merged = merge_incidents(merged, update)

    assert merged == [incident for update in updates for incident in update]


def test_identical_payloads_with_different_source_identity_or_position_survive():
    common = {"issue": "unusual_record", "row_index": 0}
    findings = [
        {"source": "anomaly_detection", **common, "row_position": 1},
        {"source": "manual_review", **common, "row_position": 1},
        {
            "source": "anomaly_detection",
            **common,
            "row_position": 1,
            "incident_id": "finding-2",
        },
        {"source": "anomaly_detection", **common, "row_position": 2},
        {"source": "anomaly_detection", **common, "row_position": True},
    ]

    merged = merge_incidents([findings[0]], findings[1:])

    assert merged == findings


def test_incident_reducer_rejects_invalid_state_updates():
    with pytest.raises(TypeError, match="must be lists"):
        merge_incidents([], {"source": "schema"})
    with pytest.raises(TypeError, match="contain dictionaries"):
        merge_incidents([], ["invalid"])


def test_workflow_aggregates_all_four_parallel_incident_updates(monkeypatch):
    branches = {
        "schema_analysis_node": {"source": "schema", "issue": "missing_column"},
        "quality_analysis_node": {"source": "quality", "issue": "missing_values"},
        "drift_analysis_node": {"source": "drift", "issue": "distribution_drift"},
        "anomaly_analysis_node": {
            "source": "anomaly_detection",
            "issue": "unusual_record",
            "row_position": 4,
            "row_index": 2,
        },
    }

    for node_name, incident in branches.items():
        monkeypatch.setattr(
            workflow_module,
            node_name,
            lambda state, finding=incident: {"incidents": [finding]},
        )

    monkeypatch.setattr(
        workflow_module,
        "root_cause_node",
        lambda state: {
            "root_cause_results": {"investigation_status": "completed"}
        },
    )
    monkeypatch.setattr(
        workflow_module,
        "recovery_planning_node",
        lambda state: {
            "recovery_plan": {
                "planning_status": "failed",
                "execution_allowed": False,
                "actions": [],
            }
        },
    )

    result = workflow_module.build_workflow().invoke(
        {"incidents": []},
        config={"configurable": {"thread_id": "parallel-incidents-test"}},
    )

    assert {incident["source"] for incident in result["incidents"]} == {
        "schema",
        "quality",
        "drift",
        "anomaly_detection",
    }
    assert result["incident_summary"]["total_incidents"] == 4
    assert result["incident_summary"]["affected_row_positions"] == [4]
    assert result["has_incidents"] is True


def test_route_after_aggregation_requires_boolean_state():
    with pytest.raises(KeyError, match="has_incidents"):
        route_after_aggregation({})

    for invalid in (None, 0, 1, "false"):
        with pytest.raises(TypeError, match="must be a boolean"):
            route_after_aggregation({"has_incidents": invalid})


@pytest.mark.parametrize(
    "has_incidents, expected",
    [(True, "investigate"), (False, "healthy")],
)
def test_route_after_aggregation_selects_expected_branch(has_incidents, expected):
    assert route_after_aggregation({"has_incidents": has_incidents}) == expected


@pytest.mark.parametrize(
    "approval, expected",
    [
        ({"decision": "approve", "approved": True}, "execute"),
        ({"decision": "approve", "approved": 1}, "stop"),
        ({"decision": "approve", "approved": False}, "stop"),
        ({"decision": "reject", "approved": False}, "stop"),
        ({}, "stop"),
        (None, "stop"),
        ("approve", "stop"),
    ],
)
def test_route_after_approval_requires_explicit_approval(approval, expected):
    state = {} if approval is None else {"approval_result": approval}
    assert route_after_approval(state) == expected


def test_quality_analysis_only_emits_actual_missing_and_configured_rule_findings(
    monkeypatch,
):
    df = pd.DataFrame({"age": [20, -1], "complete": [1, 2]})
    monkeypatch.setattr(nodes, "load_current_dataset", lambda state: df)

    result = nodes.quality_analysis_node({
        "business_rules": {"age": {"type": "non_negative"}}
    })

    assert not any(
        incident["issue"] == "missing_values" and incident["count"] == 0
        for incident in result["incidents"]
    )
    assert any(
        incident["issue"] == "business_rule_violation"
        and incident["column"] == "age"
        and incident["row_positions"] == [1]
        for incident in result["incidents"]
    )


def test_anomaly_analysis_incidents_preserve_duplicate_index_positions(
    monkeypatch,
):
    df = pd.DataFrame({"value": range(8)}, index=[0, 0, 1, 1, 2, 2, 3, 3])
    monkeypatch.setattr(nodes, "load_current_dataset", lambda state: df)
    monkeypatch.setattr(
        nodes,
        "detect_anomalies",
        lambda frame: {
            "anomalies": [
                {"row_position": 1, "row_index": 0, "anomaly_score": 0.8}
            ]
        },
    )

    result = nodes.anomaly_analysis_node({})
    incident = result["incidents"][0]

    assert incident == {
        "source": "anomaly_detection",
        "issue": "unusual_record",
        "row_position": 1,
        "row_index": 0,
        "anomaly_score": 0.8,
    }


def test_aggregate_findings_handles_missing_optional_fields_and_row_positions():
    result = nodes.aggregate_findings_node({
        "incidents": [
            {"source": "schema"},
            {"issue": "unusual_record", "row_position": 1, "row_index": 0},
            {"source": "anomaly_detection", "row_position": 2, "row_index": 0},
            "malformed incident",
        ]
    })

    summary = result["incident_summary"]
    assert summary["source_counts"] == {
        "schema": 1,
        "unknown": 2,
        "anomaly_detection": 1,
    }
    assert summary["issue_counts"] == {
        "unknown": 3,
        "unusual_record": 1,
    }
    assert summary["affected_rows"] == [0]
    assert summary["affected_row_positions"] == [1, 2]
    assert summary["malformed_incident_count"] == 4
    assert summary["total_incidents"] == 4


def test_aggregate_findings_reports_malformed_incident_fields():
    result = nodes.aggregate_findings_node({
        "incidents": [{
            "source": [],
            "issue": "invalid_source_type",
            "column": [],
            "row_position": "2",
        }]
    })

    summary = result["incident_summary"]
    assert summary["malformed_incident_count"] == 1
    assert summary["source_counts"] == {"unknown": 1}
    assert summary["issue_counts"] == {"invalid_source_type": 1}
    assert summary["affected_columns"] == []
    assert summary["affected_row_positions"] == []


def test_healthy_branch_marks_investigation_not_required_without_actions():
    healthy = nodes.healthy_report_node({})
    assert healthy["root_cause_results"]["investigation_status"] == "not_required"


@pytest.mark.parametrize(
    "response, expected_decision, expected_approved",
    [
        ({"decision": "approve"}, "approve", True),
        ({"decision": "approve", "approved": True}, "approve", True),
        ({"decision": "approve", "approved": False}, "invalid", False),
        ({"decision": "reject"}, "reject", False),
        ({"decision": "unknown"}, "invalid", False),
        ({}, "invalid", False),
        (None, "invalid", False),
        ("not an approval object", "invalid", False),
    ],
)
def test_human_approval_node_routes_invalid_responses_to_stop(
    monkeypatch,
    response,
    expected_decision,
    expected_approved,
):
    monkeypatch.setattr(nodes, "interrupt", lambda payload: response)
    state = {
        "recovery_plan": {
            "planning_status": "completed",
            "execution_allowed": False,
            "overall_strategy": "Review findings",
            "manual_investigations": [],
            "overall_risk": "low",
            "actions": [{
                "action_type": "review_missing_values",
                "target_column": None,
                "rationale": "Review reported missing values.",
                "proposed_steps": ["Review affected records."],
                "parameters": {},
                "risk_level": "low",
                "reversible": True,
                "validation_check": "Re-run data-quality validation.",
                "requires_human_approval": True,
            }],
        }
    }

    result = nodes.human_approval_node(state)
    approval = result["approval_result"]

    assert approval["decision"] == expected_decision
    assert approval["approved"] is expected_approved
    assert route_after_approval(result) == (
        "execute" if expected_approved else "stop"
    )
    if expected_decision == "invalid":
        assert approval["message"] == "Invalid approval response; workflow stopped."


@pytest.mark.parametrize(
    "plan",
    [
        {
            "planning_status": "failed",
            "execution_allowed": False,
            "actions": [],
        },
        {
            "planning_status": "completed",
            "execution_allowed": False,
            "overall_strategy": "No actions",
            "manual_investigations": [],
            "overall_risk": "low",
            "actions": [],
        },
    ],
)
def test_failed_or_actionless_plan_does_not_interrupt_for_approval(
    monkeypatch,
    plan,
):
    def unexpected_interrupt(payload):
        pytest.fail("A failed plan must not request approval.")

    monkeypatch.setattr(nodes, "interrupt", unexpected_interrupt)
    result = nodes.human_approval_node({"recovery_plan": plan})

    assert result["approval_result"]["decision"] == "not_required"
    assert result["approval_result"]["approved"] is False
    assert route_after_approval(result) == "stop"


def _validate_recovered_dataframe(monkeypatch, dataframe, expected_schema, rules=None):
    monkeypatch.setattr(nodes, "load_dataset", lambda path: (dataframe, {}))
    state = {
        "recovery_results": {"recovered_file": "recovered.csv"},
        "expected_schema": expected_schema,
    }
    if rules is not None:
        state["business_rules"] = rules
    return nodes.post_recovery_validation_node(state)["post_recovery_validation"]


def test_post_recovery_validation_succeeds_and_separates_metadata(monkeypatch):
    df = pd.DataFrame({
        "age": [20, 30],
        "recovery_missing_age": [False, False],
    })

    result = _validate_recovered_dataframe(
        monkeypatch,
        df,
        {"age": "integer"},
    )

    assert result["is_valid"] is True
    assert result["manual_review_issues"] == []
    assert result["recovery_metadata_columns"] == ["recovery_missing_age"]


def test_post_recovery_validation_reports_schema_violations(monkeypatch):
    result = _validate_recovered_dataframe(
        monkeypatch,
        pd.DataFrame({"age": [20], "unexpected": ["x"]}),
        {"age": "integer", "required": "string"},
    )

    assert result["is_valid"] is False
    assert any("Missing expected column: required" in issue
               for issue in result["manual_review_issues"])
    assert any("Unexpected column requires schema review: unexpected" in issue
               for issue in result["manual_review_issues"])


def test_post_recovery_validation_reports_remaining_quality_violations(
    monkeypatch,
):
    result = _validate_recovered_dataframe(
        monkeypatch,
        pd.DataFrame({"age": [20, None]}),
        {"age": "integer"},
    )

    assert result["is_valid"] is False
    assert any("missing values remain in age" in issue
               for issue in result["manual_review_issues"])


def test_post_recovery_validation_reports_configured_business_rule_violations(
    monkeypatch,
):
    result = _validate_recovered_dataframe(
        monkeypatch,
        pd.DataFrame({"amount": [-1, 10]}),
        {"amount": "integer"},
        {"amount": {"type": "non_negative"}},
    )

    assert result["is_valid"] is False
    assert result["business_rule_results"]["violations"][0]["count"] == 1
    assert any("non_negative" in issue
               for issue in result["manual_review_issues"])


def test_post_recovery_validation_reports_missing_business_rule_column(
    monkeypatch,
):
    result = _validate_recovered_dataframe(
        monkeypatch,
        pd.DataFrame({"amount": [10, 20]}),
        {"amount": "integer"},
        {"required_reference": {"type": "unique"}},
    )

    assert result["is_valid"] is False
    assert result["business_rule_results"]["missing_rule_columns"] == [
        "required_reference"
    ]
    assert any(
        "column 'required_reference' is missing" in issue
        for issue in result["manual_review_issues"]
    )


def test_recovery_planning_node_passes_original_business_rule_configuration(
    monkeypatch,
):
    rules = {"amount": {"type": "non_negative"}}
    observed = {}

    def fake_create_recovery_plan(**kwargs):
        observed.update(kwargs)
        return {"planning_status": "failed", "actions": []}

    monkeypatch.setattr(nodes, "create_recovery_plan", fake_create_recovery_plan)
    nodes.recovery_planning_node({
        "root_cause_results": {"investigation_status": "completed"},
        "incident_summary": {"total_incidents": 1},
        "incidents": [{"source": "data_quality"}],
        "business_rules": rules,
    })

    assert observed["business_rules"] is rules


def test_post_recovery_validation_rejects_missing_or_invalid_state_fields(
    monkeypatch,
):
    with pytest.raises(ValueError, match="output path"):
        nodes.post_recovery_validation_node({"recovery_results": {}})

    monkeypatch.setattr(
        nodes,
        "load_dataset",
        lambda path: (pd.DataFrame({"age": [20]}), {}),
    )
    with pytest.raises(ValueError, match="expected_schema"):
        nodes.post_recovery_validation_node({
            "recovery_results": {"recovered_file": "recovered.csv"},
            "expected_schema": [],
        })

    with pytest.raises(ValueError, match="business_rules"):
        nodes.post_recovery_validation_node({
            "recovery_results": {"recovered_file": "recovered.csv"},
            "expected_schema": {"age": "integer"},
            "business_rules": [],
        })
