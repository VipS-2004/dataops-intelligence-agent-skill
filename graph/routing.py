
from typing import Literal

from graph.state import DataOpsState


def route_after_aggregation(state: DataOpsState) -> Literal["investigate", "healthy"]:
    if "has_incidents" not in state:
        raise KeyError("Workflow state is missing required field 'has_incidents'.")

    has_incidents = state["has_incidents"]
    if not isinstance(has_incidents, bool):
        raise TypeError("'has_incidents' must be a boolean.")

    if has_incidents:
        return "investigate"

    return "healthy"


def route_after_approval(state: DataOpsState) -> Literal["execute", "stop"]:
    approval = state.get("approval_result")
    if not isinstance(approval, dict):
        return "stop"

    if approval.get("decision") == "approve" and approval.get("approved") is True:
        return "execute"

    return "stop"