
from typing import Annotated, Any, TypedDict


def _same_incident(left: object, right: object) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _same_incident(left[key], right[key])
            for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _same_incident(left_item, right_item)
            for left_item, right_item in zip(left, right)
        )
    if isinstance(left, tuple) and isinstance(right, tuple):
        return len(left) == len(right) and all(
            _same_incident(left_item, right_item)
            for left_item, right_item in zip(left, right)
        )
    try:
        return bool(left == right)
    except (TypeError, ValueError):
        return False


def merge_incidents(
    existing: list[dict],
    updates: list[dict],
) -> list[dict]:
    """Merge updates, dropping only structurally identical findings.

    Source, issue, identity, and physical row-position differences are retained.
    Scalar types are significant, so (for example) row position ``1`` and
    ``True`` are not treated as the same finding.
    """
    if not isinstance(existing, list) or not isinstance(updates, list):
        raise TypeError("Incident state updates must be lists.")

    merged = list(existing)
    if any(not isinstance(incident, dict) for incident in merged + updates):
        raise TypeError("Incident state updates must contain dictionaries.")

    for incident in updates:
        if not any(_same_incident(incident, previous) for previous in merged):
            merged.append(incident)

    return merged

#  Nrml dict = a container that stores data.

# Defines the structure of the state that travels through your entire LangGraph workflow

class DataOpsState(TypedDict, total=False):        #  total=False means all fields inside our TypedDict are optional.

    # Input information
    dataset_path: str
    baseline_path: str
    expected_schema: dict[str, str]
    business_rules: dict[str, dict[str, Any]]

    # Analysis results
    schema_results: dict
    quality_results: dict
    drift_results: dict
    anomaly_results: dict

    # Combined findings from parallel nodes
    incidents: Annotated[list[dict], merge_incidents]

    incident_summary: dict
    has_incidents: bool

    root_cause_results: dict

    recovery_plan: dict

    approval_result: dict
    recovery_results: dict
    post_recovery_validation: dict