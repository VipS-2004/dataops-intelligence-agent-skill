
from typing import Annotated, TypedDict  # a blueprint describing what keys and value types that container is expected to have.
import operator

#  Nrml dict = a container that stores data.

# Defines the structure of the state that travels through your entire LangGraph workflow

class DataOpsState(TypedDict, total=False):        #  total=False means all fields inside our TypedDict are optional.

    # Input information
    dataset_path: str
    baseline_path: str
    expected_schema: dict[str, str]

    # Analysis results
    schema_results: dict
    quality_results: dict
    drift_results: dict
    anomaly_results: dict

    # Combined findings from parallel nodes
    incidents: Annotated[list[dict], operator.add]

    incident_summary: dict
    has_incidents: bool

    root_cause_results: dict

    recovery_plan: dict

    approval_result: dict
    recovery_results: dict
    post_recovery_validation: dict