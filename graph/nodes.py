
from graph.state import DataOpsState

from tools.ingestion import load_dataset
from tools.schema_validation import validate_schema
from tools.data_quality import analyze_data_quality, validate_business_rules
from tools.drift_detection import detect_drift
from tools.anomaly_detection import detect_anomalies
from tools.root_cause import investigate_root_cause
from tools.recovery_planner import (
    create_recovery_plan,
    execute_recovery,
    is_complete_recovery_plan,
)
from langgraph.types import interrupt

from collections import Counter
from numbers import Integral

# Load the current dataset
def load_current_dataset(state):

    dataset_path = state.get("dataset_path")
    if not isinstance(dataset_path, str) or not dataset_path:
        raise ValueError("'dataset_path' must be a non-empty path string.")

    df, _ = load_dataset(
        dataset_path
    )

    return df


# 1. Schema analysis node
def schema_analysis_node(state: DataOpsState):

    df = load_current_dataset(state)

    expected_schema = state.get("expected_schema")
    if not isinstance(expected_schema, dict):
        raise ValueError("'expected_schema' must be provided as a dictionary.")

    results = validate_schema(df, expected_schema)

    incidents = []

    for column in results["missing_columns"]:  # Expected columns that are absent from the dataset
        incidents.append({
            "source": "schema",
            "issue": "missing_column",
            "column": column
        })

    for column in results["unexpected_columns"]:  # Columns present in the dataset but not defined in the expected schema.
        incidents.append({
            "source": "schema",
            "issue": "unexpected_column",
            "column": column
        })

    for mismatch in results["type_mismatches"]:  # Columns that exist but have an incompatible data type.  Suppose the dataset has income stored as a string, but the expected type is float.
        incidents.append({
            "source": "schema",
            "issue": "type_mismatch",
            **mismatch
        })


    return {
        "schema_results": results,
        "incidents": incidents
    }

# The ** operator unpacks a dictionary into another dictionary

# For example:

# mismatch = {
#     "column": "income",
#     "expected": "float",
#     "actual": "object"
# }

# incident = {
#     "source": "schema",
#     "issue": "type_mismatch",
#     **mismatch
# }

# The resulting dictionary is

# {
#     "source": "schema",
#     "issue": "type_mismatch",
#     "column": "income",
#     "expected": "float",
#     "actual": "object"
# }

# Without **mismatch

# {
#     "source": "schema",
#     "issue": "type_mismatch",
#     "mismatch": {
#         "column": "income",
#         "expected": "float",
#         "actual": "object"
#     }
# }

# 2. Data quality analysis node
def quality_analysis_node(state: DataOpsState):

    df = load_current_dataset(state)

    results = analyze_data_quality(
        df,
        rules=state.get("business_rules", {})
    )

    incidents = []

    for column, count in results["missing_values"].items():
        if count:
            incidents.append({
                "source": "data_quality",
                "issue": "missing_values",
                "column": column,
                "count": count
            })

    if results["duplicate_records"] > 0:
        incidents.append({
            "source": "data_quality",
            "issue": "duplicate_records",
            "count": results["duplicate_records"]
        })

    if results["duplicate_transaction_ids"] > 0:
        incidents.append({
            "source": "data_quality",
            "issue": "duplicate_transaction_ids",
            "count": results["duplicate_transaction_ids"]
        })


    for issue, count in results["invalid_values"].items():    # For example  :- purchase_amount  -200	Invalid   	Negative purchase amount or  age  -5	Invalid	Negative age
        if count > 0:
            incidents.append({
                "source": "data_quality",
                "issue": issue,
                "count": count
            })

    for issue, count in results["range_violations"].items():
        if count > 0:
            incidents.append({
                "source": "data_quality",
                "issue": issue,
                "count": count
            })

    for column, finding in results["non_numeric_values"].items():
        incidents.append({
            "source": "data_quality",
            "issue": "non_numeric_values",
            "column": column,
            "count": finding["count"],
            "row_indexes": finding["row_indexes"],
        })

    business_rule_results = results["business_rules"]
    for violation in business_rule_results["violations"]:
        incidents.append({
            "source": "data_quality",
            "issue": "business_rule_violation",
            "column": violation["column"],
            "rule": violation["rule"],
            "count": violation["count"],
            "row_positions": violation.get("row_positions", []),
            "row_indexes": violation.get("row_indexes", []),
        })

    for column in business_rule_results["missing_rule_columns"]:
        incidents.append({
            "source": "data_quality",
            "issue": "business_rule_missing_column",
            "column": column,
        })

    return {
        "quality_results": results,
        "incidents": incidents
    }


# 3. Drift detection node
def drift_analysis_node(state: DataOpsState):

    current_df = load_current_dataset(state)

    baseline_path = state.get("baseline_path")
    if not isinstance(baseline_path, str) or not baseline_path:
        raise ValueError("'baseline_path' must be a non-empty path string.")

    baseline_df, _ = load_dataset(
        baseline_path
    )

    results = detect_drift(
        baseline_df,
        current_df
    )

    incidents = []

    for column in results["drifted_columns"]:

        metrics = results["columns"][column]

        incidents.append({
            "source": "drift_detection",
            "issue": "distribution_drift",
            "column": column,
            "psi": metrics["psi"],
            "ecdf_distance": metrics["ecdf_distance"]
        })

    return {
        "drift_results": results,
        "incidents": incidents
    }


# 4. Anomaly detection node
def anomaly_analysis_node(state: DataOpsState):

    df = load_current_dataset(state)

    results = detect_anomalies(df)

    incidents = []

    for anomaly in results["anomalies"]:
        incidents.append({
            "source": "anomaly_detection",
            "issue": "unusual_record",
            "row_position": anomaly["row_position"],
            "row_index": anomaly["row_index"],
            "anomaly_score": anomaly["anomaly_score"]
        })

    return {
        "anomaly_results": results,
        "incidents": incidents
    }





def aggregate_findings_node(state: DataOpsState):
    """Aggregate findings and report malformed entries in a dedicated count."""

    incidents = state.get("incidents", [])
    if not isinstance(incidents, list):
        raise TypeError("'incidents' must be a list.")

    source_counts = Counter()
    issue_counts = Counter()
    affected_columns = set()
    affected_rows = []
    affected_row_positions = set()
    malformed_incident_count = 0

    for incident in incidents:
        if not isinstance(incident, dict):
            source_counts["unknown"] += 1
            issue_counts["unknown"] += 1
            malformed_incident_count += 1
            continue

        source = incident.get("source")
        issue = incident.get("issue")
        malformed = (
            not isinstance(source, str)
            or not source
            or not isinstance(issue, str)
            or not issue
        )
        source_counts[source if isinstance(source, str) and source else "unknown"] += 1
        issue_counts[issue if isinstance(issue, str) and issue else "unknown"] += 1

        column = incident.get("column")
        if isinstance(column, str):
            affected_columns.add(column)
        elif "column" in incident:
            malformed = True

        if "row_index" in incident:
            row_index = incident["row_index"]
            if not any(repr(row_index) == repr(existing) for existing in affected_rows):
                affected_rows.append(row_index)

        row_position = incident.get("row_position")
        if "row_position" in incident and (
            not isinstance(row_position, Integral)
            or isinstance(row_position, bool)
            or int(row_position) < 0
        ):
            malformed = True
        if (
            isinstance(row_position, Integral)
            and not isinstance(row_position, bool)
            and int(row_position) >= 0
        ):
            affected_row_positions.add(int(row_position))
        if malformed:
            malformed_incident_count += 1

    summary = {
        "total_incidents": len(incidents),
        "malformed_incident_count": malformed_incident_count,
        "source_counts": dict(source_counts),
        "issue_counts": dict(issue_counts),
        "affected_columns": sorted(affected_columns),
        "affected_rows": sorted(
            affected_rows,
            key=lambda value: (type(value).__name__, repr(value))
        ),
        "affected_row_positions": sorted(affected_row_positions),
    }

    return {
        "incident_summary": summary,
        "has_incidents": len(incidents) > 0
    }



def root_cause_node(state: DataOpsState):

    print("\nRunning LLM root-cause investigation...")

    incidents = state.get("incidents")
    incident_summary = state.get("incident_summary")
    if not isinstance(incidents, list):
        raise TypeError("'incidents' must be a list.")
    if not isinstance(incident_summary, dict):
        raise TypeError("'incident_summary' must be a dictionary.")

    results = investigate_root_cause(
        incidents=incidents,
        incident_summary=incident_summary
    )

    status = results.get("investigation_status", "unknown")

    if status == "failed":
        print("\nRoot-cause investigation failed.")
        print("Recovery planning must not rely on unverified hypotheses.")

    elif status == "completed":
        print("\nRoot-cause investigation completed.")

    else:
        print(f"\nUnexpected investigation status: {status}")

    return {
        "root_cause_results": results
    }



def healthy_report_node(_state: DataOpsState):

    print("\nHealthy dataset branch selected.")

    return {
        "root_cause_results": {
            "investigation_status": "not_required",
            "overall_assessment": "No incidents detected.",
            "hypotheses": [],
            "data_limitations": []
        }
    }



def recovery_planning_node(state: DataOpsState):

    print("\nGenerating recovery plan...")

    root_cause_results = state.get("root_cause_results")
    incident_summary = state.get("incident_summary")
    incidents = state.get("incidents")
    business_rules = state.get("business_rules", {})
    if not isinstance(root_cause_results, dict):
        raise TypeError("'root_cause_results' must be a dictionary.")
    if not isinstance(incident_summary, dict):
        raise TypeError("'incident_summary' must be a dictionary.")
    if not isinstance(incidents, list):
        raise TypeError("'incidents' must be a list.")
    if not isinstance(business_rules, dict):
        raise TypeError("'business_rules' must be a dictionary.")

    plan = create_recovery_plan(
        root_cause_results=root_cause_results,
        incident_summary=incident_summary,
        incidents=incidents,
        business_rules=business_rules
    )

    return {
        "recovery_plan": plan
    }

def human_approval_node(state: DataOpsState):
    """Fail closed on approval.

    Only ``decision="approve"`` can execute. A malformed reply, missing or
    unknown decision, or an approval not explicitly true becomes an invalid
    denial; rejection remains a denial. Plans without valid actions do not
    interrupt and return ``not_required``.
    """

    plan = state.get("recovery_plan")

    if (
        not isinstance(plan, dict)
        or not is_complete_recovery_plan(plan)
        or any(
            not isinstance(action, dict)
            or action.get("requires_human_approval") is not True
            or not isinstance(action.get("parameters", {}), dict)
            for action in plan.get("actions", [])
        )
    ):
        return {
            "approval_result": {
                "decision": "not_required",
                "approved": False,
                "message": "No valid recovery actions available for approval."
            }
        }

    print("\nWaiting for human approval...")

    approval = interrupt({
        "type": "recovery_plan_approval",
        "message": "Review the recovery plan and approve or reject it.",
        "overall_strategy": plan.get("overall_strategy"),
        "overall_risk": plan.get("overall_risk"),
        "actions": plan.get("actions", [])
    })

    if not isinstance(approval, dict):
        approval = {}

    decision = approval.get("decision")
    if decision not in ("approve", "reject"):
        decision = "invalid"
        approved = False
        message = "Invalid approval response; workflow stopped."
    elif decision == "approve" and approval.get("approved", True) is not True:
        decision = "invalid"
        approved = False
        message = "Invalid approval response; workflow stopped."
    else:
        approved = decision == "approve"
        message = None

    approval_result = {
        "decision": decision,
        "approved": approved,
        "reviewer_note": approval.get("note", ""),
    }
    if message is not None:
        approval_result["message"] = message

    return {"approval_result": approval_result}

# But there are two important details:(recovery_execution_node)

# 1. It doesn't blindly follow the LLM. The recovery plan must first be approved by the human, and execute_recovery() checks that approval.

# 2. It doesn't modify the original dataset. Your implementation creates a deep copy using df.copy(deep=True) and applies the recovery actions to that copy.



def recovery_execution_node(state: DataOpsState):

    print("\nExecuting approved recovery actions...")

    dataset_path = state.get("dataset_path")
    recovery_plan = state.get("recovery_plan")
    incidents = state.get("incidents")
    if not isinstance(dataset_path, str) or not dataset_path:
        raise ValueError("'dataset_path' must be a non-empty path string.")
    if not isinstance(recovery_plan, dict):
        raise TypeError("'recovery_plan' must be a dictionary.")
    if not isinstance(incidents, list):
        raise TypeError("'incidents' must be a list.")

    results = execute_recovery(
        dataset_path=dataset_path,
        recovery_plan=recovery_plan,
        approval_result=state.get("approval_result", {}),
        incidents=incidents
    )

    return {
        "recovery_results": results
    }


def post_recovery_validation_node(state: DataOpsState):

    recovery_results = state.get("recovery_results", {})
    if not isinstance(recovery_results, dict):
        raise TypeError("'recovery_results' must be a dictionary.")

    recovered_path = recovery_results.get("recovered_file")
    if not recovered_path:
        raise ValueError("Recovery output path is unavailable.")

    expected_schema = state.get("expected_schema")
    if not isinstance(expected_schema, dict):
        raise ValueError("'expected_schema' must be provided as a dictionary.")

    business_rules = state.get("business_rules", {})
    if not isinstance(business_rules, dict):
        raise ValueError("'business_rules' must be a dictionary.")

    recovered_df, _ = load_dataset(recovered_path)
    schema_results = validate_schema(
        recovered_df,
        expected_schema
    )
    recovery_metadata_columns = [
        column for column in schema_results["unexpected_columns"]
        if (
            column.startswith("recovery_")
            or (
                column.endswith(("_original", "_quarantined"))
                and column.rsplit("_", 1)[0] in expected_schema
                and column.rsplit("_", 1)[0] in recovered_df.columns
            )
        )
    ]
    source_columns = [
        column for column in recovered_df.columns
        if column not in recovery_metadata_columns
    ]
    quality_results = analyze_data_quality(
        recovered_df[source_columns]
    )
    business_rule_results = validate_business_rules(
        recovered_df[source_columns],
        rules=business_rules
    )

    manual_review_issues = []

    for column in schema_results["missing_columns"]:
        manual_review_issues.append(f"Missing expected column: {column}")
    for column in schema_results["unexpected_columns"]:
        if column in recovery_metadata_columns:
            continue
        manual_review_issues.append(
            f"Unexpected column requires schema review: {column}"
        )
    for mismatch in schema_results["type_mismatches"]:
        manual_review_issues.append(
            f"Type mismatch in {mismatch['column']}: "
            f"expected {mismatch['expected']}, found {mismatch['actual']}"
        )
    for column, count in quality_results["missing_values"].items():
        if count:
            manual_review_issues.append(
                f"{count} missing values remain in {column}."
            )
    if quality_results["duplicate_records"]:
        manual_review_issues.append(
            f"{quality_results['duplicate_records']} duplicate records remain."
        )
    if quality_results["duplicate_transaction_ids"]:
        manual_review_issues.append(
            f"{quality_results['duplicate_transaction_ids']} duplicate "
            "transaction IDs remain."
        )
    for issue, count in quality_results["invalid_values"].items():
        if count:
            manual_review_issues.append(f"{count} {issue.replace('_', ' ')} remain.")
    for issue, count in quality_results["range_violations"].items():
        if count:
            manual_review_issues.append(f"{count} {issue.replace('_', ' ')} remain.")
    for column, finding in quality_results["non_numeric_values"].items():
        manual_review_issues.append(
            f"{finding['count']} non-numeric values remain in {column}."
        )
    for column in business_rule_results["missing_rule_columns"]:
        manual_review_issues.append(
            f"Business rule cannot be checked because column '{column}' is missing."
        )
    for violation in business_rule_results["violations"]:
        if violation["count"]:
            manual_review_issues.append(
                violation.get("message")
                or (
                    f"{violation['count']} values in {violation['column']} "
                    f"still violate the {violation['rule']} business rule."
                )
            )

    return {
        "post_recovery_validation": {
            "schema_results": schema_results,
            "quality_results": quality_results,
            "business_rule_results": business_rule_results,
            "recovery_metadata_columns": recovery_metadata_columns,
            "manual_review_issues": manual_review_issues,
            "is_valid": not manual_review_issues,
        }
    }