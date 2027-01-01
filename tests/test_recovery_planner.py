
import json

import numpy as np
import pandas as pd
import pytest

import tools.recovery_planner as recovery


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def make_action(
    action_type,
    parameters=None,
    target_column=None,
    requires_human_approval=True,
):
    return {
        "action_type": action_type,
        "target_column": target_column,
        "rationale": "Review the reported data issue.",
        "proposed_steps": ["Review the affected records."],
        "parameters": parameters or {},
        "risk_level": "low",
        "reversible": True,
        "validation_check": "Re-run validation after review.",
        "requires_human_approval": requires_human_approval,
    }


def make_plan(actions=None, planning_status="completed"):
    return {
        "overall_strategy": "Conservative recovery",
        "actions": actions or [],
        "manual_investigations": [],
        "overall_risk": "medium",
        "execution_allowed": False,
        "planning_status": planning_status,
    }


def make_approval():
    return {
        "decision": "approve",
        "approved": True,
    }


def create_dataset(tmp_path, data):
    source = tmp_path / "current.csv"
    pd.DataFrame(data).to_csv(source, index=False)
    return source


def execute(
    tmp_path,
    data,
    actions,
    incidents=None,
    approval=None,
    output_name="recovered.csv",
):
    source = create_dataset(tmp_path, data)
    output = tmp_path / output_name

    result = recovery.execute_recovery(
        dataset_path=str(source),
        recovery_plan=make_plan(actions),
        approval_result=approval or make_approval(),
        incidents=incidents or [],
        output_path=str(output),
    )

    return result, source, output


# --------------------------------------------------
# Input validation
# --------------------------------------------------

def test_valid_recovery_inputs():
    recovery.validate_recovery_inputs(
        {"investigation_status": "completed"},
        {"incident_count": 1},
        [{"source": "schema_validation"}],
    )


@pytest.mark.parametrize(
    "root_cause, summary, incidents",
    [
        ([], {}, []),
        ({}, [], []),
        ({}, {}, {}),
        ({}, {}, ["invalid incident"]),
    ],
)
def test_invalid_recovery_inputs(root_cause, summary, incidents):
    with pytest.raises(TypeError):
        recovery.validate_recovery_inputs(
            root_cause,
            summary,
            incidents,
        )


def test_non_json_serializable_inputs_are_rejected():
    with pytest.raises(ValueError, match="JSON serializable"):
        recovery.validate_recovery_inputs(
            {"value": float("nan")},
            {},
            [],
        )


# --------------------------------------------------
# Recovery planning
# --------------------------------------------------

def test_empty_incidents_return_no_recovery_plan(monkeypatch):
    def should_not_be_called():
        pytest.fail("LLM should not be called for empty incidents")

    monkeypatch.setattr(recovery, "get_llm", should_not_be_called)

    result = recovery.create_recovery_plan(
        {"investigation_status": "not_required"},
        {},
        [],
    )

    assert result["planning_status"] == "completed"
    assert result["actions"] == []
    assert result["execution_allowed"] is False
    assert result["overall_risk"] == "low"


def test_failed_investigation_never_creates_completed_plan_without_incidents():
    result = recovery.create_recovery_plan(
        {"investigation_status": "failed"},
        {},
        [],
    )

    assert result["planning_status"] == "failed"
    assert result["execution_allowed"] is False
    assert result["actions"] == []


def test_failed_root_cause_blocks_recovery_planning(monkeypatch):
    def should_not_be_called():
        pytest.fail("LLM should not be called after failed investigation")

    monkeypatch.setattr(recovery, "get_llm", should_not_be_called)

    result = recovery.create_recovery_plan(
        root_cause_results={"investigation_status": "failed"},
        incident_summary={"incident_count": 1},
        incidents=[{"source": "schema_validation"}],
    )

    assert result["planning_status"] == "failed"
    assert result["actions"] == []
    assert result["execution_allowed"] is False
    assert result["manual_investigations"]


@pytest.mark.parametrize(
    "investigation_status",
    [None, "failed", "not_required", "unknown"],
)
def test_noncompleted_investigations_never_create_recovery_actions(
    monkeypatch,
    investigation_status,
):
    def should_not_be_called():
        pytest.fail("Planning requires a completed root-cause investigation")

    monkeypatch.setattr(recovery, "get_llm", should_not_be_called)
    root_cause_results = {}
    if investigation_status is not None:
        root_cause_results["investigation_status"] = investigation_status

    result = recovery.create_recovery_plan(
        root_cause_results=root_cause_results,
        incident_summary={"incident_count": 1},
        incidents=[{"source": "data_quality"}],
    )

    assert result["planning_status"] == "failed"
    assert result["execution_allowed"] is False
    assert result["actions"] == []


def test_llm_failure_returns_fallback_plan(monkeypatch):
    def fail_llm():
        raise RuntimeError("LLM unavailable")

    monkeypatch.setattr(recovery, "get_llm", fail_llm)

    result = recovery.create_recovery_plan(
        root_cause_results={"investigation_status": "completed"},
        incident_summary={"incident_count": 1},
        incidents=[{"source": "schema_validation"}],
    )

    assert result["planning_status"] == "failed"
    assert result["actions"] == []
    assert result["execution_allowed"] is False
    assert "LLM unavailable" in result["manual_investigations"][0]


def test_successful_recovery_plan_requires_human_approval(monkeypatch):
    action = recovery.RecoveryAction(
        action_type="review_missing_values",
        target_column="age",
        rationale="Missing values detected",
        proposed_steps=["Review missing records"],
        parameters={"column": "age"},
        risk_level="low",
        reversible=True,
        validation_check="Check missing values",
    )

    plan = recovery.RecoveryPlan(
        overall_strategy="Review missing values",
        actions=[action],
        manual_investigations=[],
        overall_risk="low",
    )

    class FakeStructuredLLM:
        def invoke(self, messages):
            return plan

    class FakeLLM:
        def with_structured_output(self, schema, method):
            assert schema == recovery.RecoveryPlan
            assert method == "function_calling"
            return FakeStructuredLLM()

    monkeypatch.setattr(recovery, "get_llm", lambda: FakeLLM())

    result = recovery.create_recovery_plan(
        root_cause_results={"investigation_status": "completed"},
        incident_summary={"incident_count": 1},
        incidents=[{"source": "data_quality"}],
    )

    assert result["planning_status"] == "completed"
    assert result["execution_allowed"] is False
    assert len(result["actions"]) == 1
    assert result["actions"][0]["requires_human_approval"] is True


@pytest.mark.parametrize("configured_rules", [{}, {"age": {"type": "non_negative"}}])
def test_planner_rejects_unconfigured_business_rule_actions(
    monkeypatch,
    configured_rules,
):
    action = recovery.RecoveryAction(
        action_type="review_business_rule_violations",
        target_column="age",
        rationale="Review the configured constraint",
        proposed_steps=["Review flagged records"],
        parameters={"rules": {"age": {"type": "numeric_range", "min": 0}}},
        risk_level="low",
        reversible=True,
        validation_check="Re-run the configured rule",
    )
    plan = recovery.RecoveryPlan(
        overall_strategy="Manual review",
        actions=[action],
        manual_investigations=[],
        overall_risk="low",
    )

    class FakeStructuredLLM:
        def invoke(self, messages):
            return plan

    class FakeLLM:
        def with_structured_output(self, schema, method):
            return FakeStructuredLLM()

    monkeypatch.setattr(recovery, "get_llm", lambda: FakeLLM())
    result = recovery.create_recovery_plan(
        root_cause_results={"investigation_status": "completed"},
        incident_summary={"incident_count": 1},
        incidents=[{"source": "data_quality"}],
        business_rules=configured_rules,
    )

    assert result["planning_status"] == "failed"
    assert result["execution_allowed"] is False
    assert result["actions"] == []
    assert "configured rules" in result["manual_investigations"][0]


def test_planner_accepts_unchanged_subset_of_configured_business_rules(monkeypatch):
    configured_rules = {
        "age": {"type": "numeric_range", "min": 0, "max": 120},
        "amount": {"type": "non_negative"},
    }
    used_rules = {"age": configured_rules["age"]}
    action = recovery.RecoveryAction(
        action_type="review_business_rule_violations",
        target_column="age",
        rationale="Review violations of the supplied age rule.",
        proposed_steps=["Review the reported rows."],
        parameters={"rules": used_rules},
        risk_level="low",
        reversible=True,
        validation_check="Re-run the supplied age rule.",
    )
    plan = recovery.RecoveryPlan(
        overall_strategy="Manual review",
        actions=[action],
        manual_investigations=[],
        overall_risk="low",
    )

    class FakeStructuredLLM:
        def invoke(self, messages):
            return plan

    class FakeLLM:
        def with_structured_output(self, schema, method):
            return FakeStructuredLLM()

    monkeypatch.setattr(recovery, "get_llm", lambda: FakeLLM())
    result = recovery.create_recovery_plan(
        root_cause_results={"investigation_status": "completed"},
        incident_summary={"incident_count": 1},
        incidents=[{"source": "data_quality"}],
        business_rules=configured_rules,
    )

    assert result["planning_status"] == "completed"
    assert result["actions"][0]["parameters"]["rules"] == used_rules
    assert result["actions"][0]["requires_human_approval"] is True


def test_planner_rejects_rule_values_that_only_compare_equal_by_python_coercion(
    monkeypatch,
):
    action = recovery.RecoveryAction(
        action_type="review_business_rule_violations",
        target_column="age",
        rationale="Review violations of the supplied age rule.",
        proposed_steps=["Review the reported rows."],
        parameters={"rules": {"age": {"type": "numeric_range", "min": True}}},
        risk_level="low",
        reversible=True,
        validation_check="Re-run the supplied age rule.",
    )
    plan = recovery.RecoveryPlan(
        overall_strategy="Manual review",
        actions=[action],
        manual_investigations=[],
        overall_risk="low",
    )

    class FakeStructuredLLM:
        def invoke(self, messages):
            return plan

    class FakeLLM:
        def with_structured_output(self, schema, method):
            return FakeStructuredLLM()

    monkeypatch.setattr(recovery, "get_llm", lambda: FakeLLM())
    result = recovery.create_recovery_plan(
        root_cause_results={"investigation_status": "completed"},
        incident_summary={"incident_count": 1},
        incidents=[{"source": "data_quality"}],
        business_rules={"age": {"type": "numeric_range", "min": 1}},
    )

    assert result["planning_status"] == "failed"
    assert result["actions"] == []


# --------------------------------------------------
# Execution authorization
# --------------------------------------------------

@pytest.mark.parametrize(
    "approval",
    [
        None,
        {},
        {"decision": "reject", "approved": False},
        {"decision": "approve", "approved": False},
        {"decision": "approve", "approved": 1},
    ],
)
def test_execution_requires_explicit_approval(tmp_path, approval):
    source = create_dataset(tmp_path, {"age": [20, 30]})

    with pytest.raises(PermissionError):
        recovery.execute_recovery(
            str(source),
            make_plan(),
            approval,
            [],
            str(tmp_path / "output.csv"),
        )


def test_execution_rejects_failed_plan(tmp_path):
    source = create_dataset(tmp_path, {"age": [20, 30]})

    with pytest.raises(PermissionError, match="failed generation"):
        recovery.execute_recovery(
            str(source),
            make_plan(planning_status="failed"),
            make_approval(),
            [],
            str(tmp_path / "output.csv"),
        )


def test_execution_rejects_invalid_execution_permission(tmp_path):
    source = create_dataset(tmp_path, {"age": [20, 30]})

    plan = make_plan()
    plan["execution_allowed"] = True

    with pytest.raises(PermissionError):
        recovery.execute_recovery(
            str(source),
            plan,
            make_approval(),
            [],
            str(tmp_path / "output.csv"),
        )


def test_execution_rejects_missing_planning_status(tmp_path):
    source = create_dataset(tmp_path, {"age": [20, 30]})

    plan = make_plan()
    del plan["planning_status"]

    with pytest.raises(PermissionError):
        recovery.execute_recovery(
            str(source),
            plan,
            make_approval(),
            [],
            str(tmp_path / "output.csv"),
        )


def test_execution_rejects_completed_plan_without_actions(tmp_path):
    source = create_dataset(tmp_path, {"age": [20, 30]})

    with pytest.raises(PermissionError, match="without actions"):
        recovery.execute_recovery(
            str(source),
            make_plan(),
            make_approval(),
            [],
            str(tmp_path / "output.csv"),
        )


def test_execution_rejects_structurally_incomplete_plan(tmp_path):
    source = create_dataset(tmp_path, {"age": [20, 30]})
    plan = make_plan([make_action("review_missing_values")])
    del plan["overall_risk"]

    with pytest.raises(PermissionError, match="incomplete recovery plan"):
        recovery.execute_recovery(
            str(source),
            plan,
            make_approval(),
            [],
            str(tmp_path / "output.csv"),
        )


def test_execution_rejects_action_without_human_approval(tmp_path):
    source = create_dataset(tmp_path, {"age": [20, 30]})

    action = make_action(
        "review_missing_values",
        target_column="age",
        requires_human_approval=False,
    )

    with pytest.raises(PermissionError):
        recovery.execute_recovery(
            str(source),
            make_plan([action]),
            make_approval(),
            [],
            str(tmp_path / "output.csv"),
        )


# --------------------------------------------------
# Action validation
# --------------------------------------------------

def test_unsupported_action_is_rejected(tmp_path):
    source = create_dataset(tmp_path, {"age": [20, 30]})

    action = make_action("delete_all_records")

    with pytest.raises(ValueError, match="Unsupported action"):
        recovery.execute_recovery(
            str(source),
            make_plan([action]),
            make_approval(),
            [],
            str(tmp_path / "output.csv"),
        )


def test_invalid_action_parameters_are_rejected(tmp_path):
    source = create_dataset(tmp_path, {"age": [20, 30]})

    action = make_action("review_missing_values")
    action["parameters"] = "invalid"

    with pytest.raises(ValueError, match="parameters"):
        recovery.execute_recovery(
            str(source),
            make_plan([action]),
            make_approval(),
            [],
            str(tmp_path / "output.csv"),
        )


def test_unknown_column_is_rejected(tmp_path):
    source = create_dataset(tmp_path, {"age": [20, 30]})

    action = make_action(
        "review_missing_values",
        {"column": "unknown_column"},
    )

    with pytest.raises(ValueError, match="Unknown column"):
        recovery.execute_recovery(
            str(source),
            make_plan([action]),
            make_approval(),
            [],
            str(tmp_path / "output.csv"),
        )


# --------------------------------------------------
# Numeric conversion and quarantine
# --------------------------------------------------

def test_numeric_conversion_preserves_original_values(tmp_path):
    data = {
        "income": ["1000", "2000", "invalid", "3000"]
    }

    action = make_action(
        "coerce_numeric_with_quarantine",
        {"column": "income"},
    )

    result, source, output = execute(
        tmp_path,
        data,
        [action],
    )

    recovered = pd.read_csv(output)

    assert result["status"] == "completed"
    assert result["original_preserved"] is True

    assert "income_original" in recovered.columns
    assert "income_quarantined" in recovered.columns

    assert recovered["income"].iloc[0] == 1000
    assert recovered["income"].iloc[1] == 2000
    assert pd.isna(recovered["income"].iloc[2])

    assert recovered["income_original"].iloc[2] == "invalid"
    assert recovered["income_quarantined"].tolist() == [
        False, False, True, False
    ]

    assert result["flagged_values"]["unconvertible_income_values"] == 1
    assert result["corrected_values"]["income"] == 3

    original = pd.read_csv(source)
    assert original["income"].iloc[2] == "invalid"


def test_numeric_conversion_requires_target_column(tmp_path):
    source = create_dataset(tmp_path, {"income": ["100", "200"]})

    action = make_action("coerce_numeric_with_quarantine")

    with pytest.raises(ValueError, match="requires at least one column"):
        recovery.execute_recovery(
            str(source),
            make_plan([action]),
            make_approval(),
            [],
            str(tmp_path / "output.csv"),
        )


def test_numeric_conversion_rejects_existing_output_columns(tmp_path):
    source = create_dataset(
        tmp_path,
        {
            "income": ["100", "invalid"],
            "income_original": ["old", "old"],
        },
    )

    action = make_action(
        "coerce_numeric_with_quarantine",
        {"column": "income"},
    )

    with pytest.raises(ValueError, match="already exists"):
        recovery.execute_recovery(
            str(source),
            make_plan([action]),
            make_approval(),
            [],
            str(tmp_path / "output.csv"),
        )


# --------------------------------------------------
# Missing value review
# --------------------------------------------------

def test_missing_values_are_flagged_without_imputation(tmp_path):
    data = {
        "age": [20, None, 30],
        "income": [1000, 2000, None],
    }

    action = make_action(
        "review_missing_values",
        {"columns": ["age", "income"]},
    )

    result, source, output = execute(
        tmp_path,
        data,
        [action],
    )

    recovered = pd.read_csv(output)

    assert recovered["recovery_missing_age"].tolist() == [
        False, True, False
    ]

    assert recovered["recovery_missing_income"].tolist() == [
        False, False, True
    ]

    assert result["flagged_values"]["missing_age"] == 1
    assert result["flagged_values"]["missing_income"] == 1

    assert recovered["age"].isna().sum() == 1
    assert recovered["income"].isna().sum() == 1


def test_missing_value_review_detects_columns_automatically(tmp_path):
    data = {
        "age": [20, None, 30],
        "income": [1000, 2000, 3000],
    }

    action = make_action("review_missing_values")

    result, _, output = execute(
        tmp_path,
        data,
        [action],
    )

    recovered = pd.read_csv(output)

    assert "recovery_missing_age" in recovered.columns
    assert "recovery_missing_income" not in recovered.columns
    assert result["flagged_values"]["missing_age"] == 1


# --------------------------------------------------
# Duplicate review
# --------------------------------------------------

def test_duplicate_records_are_flagged_not_deleted(tmp_path):
    data = {
        "transaction_id": [1, 2, 2, 4],
        "amount": [100, 200, 200, 400],
    }

    action = make_action("review_duplicates")

    result, source, output = execute(
        tmp_path,
        data,
        [action],
    )

    recovered = pd.read_csv(output)

    assert recovered["recovery_duplicate_flag"].tolist() == [
        False, True, True, False
    ]

    assert recovered["recovery_duplicate_id_flag"].tolist() == [
        False, True, True, False
    ]

    assert result["flagged_values"]["duplicate_record_rows_flagged"] == 2
    assert result["flagged_values"]["duplicate_transaction_id_rows_flagged"] == 2

    assert len(recovered) == 4
    assert len(pd.read_csv(source)) == 4


def test_duplicate_review_handles_duplicate_dataframe_indexes(tmp_path):
    source = tmp_path / "current.csv"

    df = pd.DataFrame(
        {
            "transaction_id": [1, 2, 2, 4],
            "amount": [100, 200, 200, 400],
        },
        index=[0, 0, 1, 1],
    )

    df.to_csv(source, index=False)

    action = make_action("review_duplicates")

    result = recovery.execute_recovery(
        str(source),
        make_plan([action]),
        make_approval(),
        [],
        str(tmp_path / "output.csv"),
    )

    recovered = pd.read_csv(result["recovered_file"])

    assert recovered["recovery_duplicate_flag"].tolist() == [
        False, True, True, False
    ]


# --------------------------------------------------
# Business rule review
# --------------------------------------------------

def test_business_rule_violations_are_flagged(tmp_path):
    data = {
        "age": [20, -5, 130, 40],
        "purchase_amount": [100, -20, 200, 300],
    }

    action = make_action(
    "review_business_rule_violations",
    {
        "rules": {
            "age": {
                "type": "numeric_range",
                "min": 0,
                "max": 120
            },
            "purchase_amount": {
                "type": "non_negative"
            }
        }
    }
)

    result, source, output = execute(
        tmp_path,
        data,
        [action],
    )

    recovered = pd.read_csv(output)

    assert recovered["recovery_business_rule_0_flag"].tolist() == [
       False, True, True, False
    ]

    assert recovered["recovery_business_rule_1_flag"].tolist() == [
       False, True, False, False
    ]

    assert result["flagged_values"]["numeric_range_age"] == 2
    assert result["flagged_values"]["non_negative_purchase_amount"] == 1

    # Review only. No automatic correction.
    original = pd.read_csv(source)
    assert original["age"].tolist() == [20, -5, 130, 40]
    assert original["purchase_amount"].tolist() == [100, -20, 200, 300]


def test_missing_business_rule_column_is_rejected(tmp_path):

    source = create_dataset(
        tmp_path,
        {"height": [170, 180]},
    )

    action = make_action(
        "review_business_rule_violations",
        {
            "rules": {
                "salary": {
                    "type": "numeric_range",
                    "min": 10000,
                    "max": 200000
                }
            }
        }
    )

    with pytest.raises(
        ValueError,
        match="Business-rule columns not found"
    ):
        execute(
            tmp_path,
            {"height": [170, 180]},
            [action],
        )


# --------------------------------------------------
# Distribution drift
# --------------------------------------------------

def test_drift_incidents_are_recognized(tmp_path):
    data = {
        "age": [20, 30, 40],
        "income": [1000, 2000, 3000],
    }

    incidents = [
        {
            "source": "drift_detection",
            "column": "income",
        }
    ]

    action = make_action("investigate_distribution_drift")

    result, _, output = execute(
        tmp_path,
        data,
        [action],
        incidents=incidents,
    )

    recovered = pd.read_csv(output)

    assert result["status"] == "completed"
    assert "income" in result["manual_reviews"][0]
    assert "income" in recovered.columns

    # Drift investigation must not modify original data.
    assert recovered["income"].tolist() == [1000, 2000, 3000]


def test_drift_action_uses_explicit_columns(tmp_path):
    data = {
        "age": [20, 30],
        "income": [1000, 2000],
    }

    action = make_action(
        "investigate_distribution_drift",
        {"columns": ["age"]},
    )

    result, _, _ = execute(
        tmp_path,
        data,
        [action],
    )

    assert any(
        "age" in review
        for review in result["manual_reviews"]
    )


# --------------------------------------------------
# Anomaly review
# --------------------------------------------------

def test_anomaly_review_uses_row_positions(tmp_path):
    data = {
        "age": [20, 30, 40, 50],
        "income": [1000, 2000, 3000, 4000],
    }

    incidents = [
        {
            "source": "anomaly_detection",
            "row_position": 1,
            "row_index": 0,
        },
        {
            "source": "anomaly_detection",
            "row_position": 3,
            "row_index": 1,
        },
    ]

    action = make_action("review_anomalous_records")

    result, _, output = execute(
        tmp_path,
        data,
        [action],
        incidents=incidents,
    )

    recovered = pd.read_csv(output)

    assert recovered["recovery_anomaly_flag"].tolist() == [
        False, True, False, True
    ]

    assert result["flagged_values"]["anomalous_records"] == 2


def test_anomaly_review_handles_duplicate_index_labels(tmp_path):
    source = tmp_path / "current.csv"

    df = pd.DataFrame(
        {"age": [20, 30, 40]},
        index=[0, 0, 1],
    )

    df.to_csv(source, index=False)

    incidents = [
        {
            "source": "anomaly_detection",
            "row_position": 1,
            "row_index": 0,
        }
    ]

    action = make_action("review_anomalous_records")

    result = recovery.execute_recovery(
        str(source),
        make_plan([action]),
        make_approval(),
        incidents,
        str(tmp_path / "output.csv"),
    )

    recovered = pd.read_csv(result["recovered_file"])

    assert recovered["recovery_anomaly_flag"].tolist() == [
        False, True, False
    ]


def test_incident_positions_override_untrusted_plan_row_targets(tmp_path):
    data = {"age": [20, 30, 40]}
    incidents = [
        {
            "source": "anomaly_detection",
            "row_position": 1,
            "row_index": 0,
        }
    ]
    action = make_action(
        "review_anomalous_records",
        {"row_positions": [0]},
    )

    _, _, output = execute(
        tmp_path,
        data,
        [action],
        incidents=incidents,
    )
    recovered = pd.read_csv(output)

    assert recovered["recovery_anomaly_flag"].tolist() == [
        False, True, False
    ]


@pytest.mark.parametrize(
    "positions",
    [
        [-1],
        [10],
        [True],
        ["1"],
    ],
)
def test_invalid_anomaly_positions_are_rejected(tmp_path, positions):
    source = create_dataset(tmp_path, {"age": [20, 30, 40]})

    action = make_action(
        "review_anomalous_records",
        {"row_positions": positions},
    )

    with pytest.raises(ValueError, match="Invalid anomaly row position"):
        recovery.execute_recovery(
            str(source),
            make_plan([action]),
            make_approval(),
            [],
            str(tmp_path / "output.csv"),
        )


# --------------------------------------------------
# File safety
# --------------------------------------------------

def test_original_dataset_is_never_overwritten(tmp_path):
    source = create_dataset(
        tmp_path,
        {"age": [20, 30]},
    )

    original_content = source.read_bytes()

    with pytest.raises(ValueError, match="Cannot overwrite"):
        recovery.execute_recovery(
            str(source),
            make_plan(),
            make_approval(),
            [],
            str(source),
        )

    assert source.read_bytes() == original_content


def test_missing_source_file_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        recovery.execute_recovery(
            str(tmp_path / "missing.csv"),
            make_plan(),
            make_approval(),
            [],
            str(tmp_path / "output.csv"),
        )


def test_duplicate_dataframe_columns_are_rejected(tmp_path):
    source = tmp_path / "current.csv"
    source.write_text(
        "age,age\n20,30\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate column names"):
        recovery.execute_recovery(
            str(source),
            make_plan(),
            make_approval(),
            [],
            str(tmp_path / "output.csv"),
        )


def test_failed_action_does_not_overwrite_existing_output(tmp_path):
    source = create_dataset(
        tmp_path,
        {"age": [20, 30]},
    )

    output = tmp_path / "output.csv"
    output.write_text("existing output", encoding="utf-8")

    actions = [
        make_action("review_missing_values"),
        make_action("unsupported_action"),
    ]

    with pytest.raises(ValueError, match="Unsupported action"):
        recovery.execute_recovery(
            str(source),
            make_plan(actions),
            make_approval(),
            [],
            str(output),
        )

    assert output.read_text(encoding="utf-8") == "existing output"


def test_recovery_output_directory_is_created(tmp_path):
    source = create_dataset(
        tmp_path,
        {"age": [20, 30]},
    )

    output = tmp_path / "nested" / "folder" / "recovered.csv"

    result = recovery.execute_recovery(
        str(source),
        make_plan([make_action("review_missing_values")]),
        make_approval(),
        [],
        str(output),
    )

    assert output.is_file()
    assert result["status"] == "completed"


def test_recovery_report_is_json_serializable(tmp_path):
    data = {"age": [20, None, 30]}

    action = make_action(
        "review_missing_values",
        {"column": "age"},
    )

    result, _, _ = execute(
        tmp_path,
        data,
        [action],
    )

    serialized = json.dumps(result, allow_nan=False)

    assert isinstance(serialized, str)


def test_infinite_values_are_quarantined(tmp_path):

    data = {
        "income": [
            "1000",
            "inf",
            "-inf",
            "5000",
            "invalid"
        ]
    }

    action = make_action(
        "coerce_numeric_with_quarantine",
        {"columns": ["income"]}
    )

    result, source, output = execute(
        tmp_path,
        data,
        [action]
    )

    recovered = pd.read_csv(output)

    assert recovered["income_quarantined"].tolist() == [
        False, True, True, False, True
    ]

    assert recovered["income"].iloc[0] == 1000
    assert pd.isna(recovered["income"].iloc[1])
    assert pd.isna(recovered["income"].iloc[2])
    assert recovered["income"].iloc[3] == 5000
    assert pd.isna(recovered["income"].iloc[4])

    assert result["flagged_values"]["unconvertible_income_values"] == 3


def test_missing_values_are_not_quarantined(tmp_path):

    data = {
        "income": [
            "1000",
            None,
            np.nan,
            "2000"
        ]
    }

    action = make_action(
        "coerce_numeric_with_quarantine",
        {"columns": ["income"]}
    )

    result, source, output = execute(
        tmp_path,
        data,
        [action]
    )

    recovered = pd.read_csv(output)

    assert recovered["income_quarantined"].tolist() == [
        False, False, False, False
    ]

    assert result["flagged_values"]["unconvertible_income_values"] == 0

def test_temporary_file_is_cleaned_up_after_write_failure(
    tmp_path,
    monkeypatch
):
    import tools.recovery_planner as recovery

    data = {
        "income": [1000, 2000, 3000]
    }

    action = make_action(
        "review_missing_values",
        {"columns": ["income"]}
    )

    source = create_dataset(tmp_path, data)

    output = tmp_path / "recovered.csv"

    original_content = source.read_bytes()

    def failing_to_csv(self, *args, **kwargs):
        raise OSError("Simulated CSV write failure")

    monkeypatch.setattr(
        recovery.pd.DataFrame,
        "to_csv",
        failing_to_csv
    )

    with pytest.raises(
        OSError,
        match="Simulated CSV write failure"
    ):
        execute(
            tmp_path,
            data,
            [action]
        )

    temporary_files = list(
        tmp_path.glob(".recovered_*.tmp")
    )

    assert temporary_files == []

    assert source.read_bytes() == original_content

    assert not output.exists()


def test_unexpected_root_cause_status_blocks_planning(monkeypatch):

    result = recovery.create_recovery_plan(
        root_cause_results={
            "investigation_status": "unknown"
        },
        incident_summary={},
        incidents=[
            {
                "source": "data_quality",
                "issue": "missing_values"
            }
        ]
    )

    assert result["planning_status"] == "failed"
    assert result["execution_allowed"] is False
    assert result["actions"] == []        