
from typing import Literal

from graph.state import DataOpsState


def route_after_aggregation(state: DataOpsState) -> Literal["investigate", "healthy"]:

    # state["has_incidents"] will through Raises KeyError (missing value)

    if state.get("has_incidents", False):        # False is a fallback value. If has_incidents is missing, the router assumes there are no incidents
        return "investigate"                     # and sends the workflow to the healthy branch

    return "healthy"

def route_after_approval(state: DataOpsState):

    approval = state.get("approval_result", {})   # {} represents an empty dictionary. It's the fallback value

    if (approval.get("decision") == "approve" and approval.get("approved") is True):
        return "execute"

    return "stop"