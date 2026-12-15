
import json
from pathlib import Path
from numbers import Integral
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field
from langchain_core.messages import SystemMessage, HumanMessage

from tools.llm_client import get_llm

# RecoveryAction is a blueprint that defines one individual recovery action that the 
#  DataOps agent can propose when it detects a data quality problem.

# RecoveryAction is a Pydantic model that defines the structure of one proposed recovery operation.

class RecoveryAction(BaseModel):
    action_type: Literal[                       # Literal restricts the action types to the six operations your system supports
        "coerce_numeric_with_quarantine",       # converts values in a column into numeric values while preserving invalid values separately for review.
        "review_missing_values",
        "review_duplicates",
        "review_business_rule_violations",
        "investigate_distribution_drift",
        "review_anomalous_records"
    ]

# coerce_numeric_with_quarantine

#          Original value	   Result
#            """45000"""	   45000
#            """52000"""	   52000
#            """unknown"""	    NaN
#        """not available"""	NaN

# The problem is that income is expected to contain numeric values, but some entries contain text.

    # rationale = WHY is this action needed?
    # proposed_steps = HOW should it be handled?
    # validation_check = HOW DO WE VERIFY the result?

    # Field(default_factory=dict) so every RecoveryAction gets its own empty dictionary by default, where we can store action-specific parameters....we dont want every problem to have same dict 


    target_column: str | None = None                          # This means target_column is optional, and its default value is None. Not every recovery action needs one specific column
    rationale: str                                            # This explains why the recovery action is being proposed
    proposed_steps: list[str]                                 # This contains a list of steps describing how the action should be handled
    parameters: dict[str, Any] = Field(default_factory=dict)  # This  helps the recovery executor what data type it should convert the target column into and other details.
    risk_level: Literal["low", "medium", "high", "critical"]
    reversible: bool
    validation_check: str                                     # Describes how the system should verify whether the recovery action worked


# RecoveryPlan combines multiple actions into one complete recovery plan

class RecoveryPlan(BaseModel):
    overall_strategy: str                                      # A string describing the overall approach the agent wants to take to address the detected data issues
    actions: list[RecoveryAction]                              # It means the recovery plan contains a list of RecoveryAction objects.
    manual_investigations: list[str]                           # This contains a list of issues that require human investigation rather than automatic recover
    overall_risk: Literal["low", "medium", "high", "critical"]


def create_recovery_plan(
    root_cause_results: dict,
    incident_summary: dict,
    incidents: list[dict]
) -> dict:

    if not incidents:
        return {
            "overall_strategy": "No recovery required.",
            "actions": [],
            "manual_investigations": [],
            "overall_risk": "low",
            "execution_allowed": False
        }

    llm = get_llm()

    structured_llm = llm.with_structured_output(
        RecoveryPlan,                                    # we tell the LLM Generate a recovery plan that follows this Pydantic structure.
        method="function_calling"
    )

    system_prompt = """
    You are a senior DataOps recovery engineer.

    Create a structured recovery plan using the supplied evidence.

    Rules:
    1. Never invent replacement values.
    2. Never automatically delete duplicates.
    3. Never convert negative purchases to absolute values.
    4. Never automatically correct invalid ages.
    5. Preserve original values during numeric conversion.
    6. Investigate distribution drift without modifying distributions.
    7. Statistical anomalies are not necessarily errors.
    8. Every action requires human approval.
    9. Include a validation check for every action.
    10. Do not execute recovery operations.
    11. Use only these exact values for risk_level and overall_risk:
        low, medium, high, or critical. Do not combine labels.
    """

    human_prompt = f"""
    Root cause investigation:
    {json.dumps(root_cause_results, indent=2)}

    Incident summary:
    {json.dumps(incident_summary, indent=2)}

    Individual incidents:
    {json.dumps(incidents, indent=2)}

    Return a structured recovery plan.
    """

    result = structured_llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt)
    ])

    plan = result.model_dump()     # result is a Pydantic model object
                                   # .model_dump() converts it into a regular Python dictionary.

    for action in plan["actions"]:
        action["requires_human_approval"] = True      # This adds a new key-value pair to the current dictionary.

    plan["execution_allowed"] = False                  # This adds another key to the main plan dictionary.

    return plan


# Notice that this function receives the "approval_result" separately from the recovery plan.
#  This allows it to verify approval independently

def execute_recovery(              # It returns a dictionary containing recovery execution results.
    dataset_path: str,
    recovery_plan: dict,
    approval_result: dict,          # Decision received from the human approval node
    incidents: list[dict]
) -> dict:

    if (
        not isinstance(approval_result, dict)            # Checks whether approval_result is actually a Python dictionary.
        or approval_result.get("decision") != "approve"
        or approval_result.get("approved") is not True
    ):
        raise PermissionError("Recovery not approved.")   # This raises a Python exception and stops execution of this function

    source_path = Path(dataset_path)                       # Convert paths into Path objects
    output_path = Path("outputs/recovered_current.csv")    # Convert paths into Path objects

    if not source_path.exists():
        raise FileNotFoundError(source_path)

    if source_path.resolve() == output_path.resolve():         # If they point to the same location, the condition becomes True and raises a ValueError.
        raise ValueError("Cannot overwrite original dataset.")

    df = pd.read_csv(source_path)
    recovered = df.copy(deep=True)   # creates a separate DataFrame containing a copy of the data

    # These are containers that will store information as recovery progresses

    applied_actions = []    # Stores recovery actions that were actually processed
    manual_reviews = []     # Stores issues that still need human investigation
    corrected_values = {}    #  count :-the number of values corrected in a particular column
    flagged_values = {}     # It can store information about these suspicious values that may  require human investigation  

    # why set instead of list :- 1. no duplicate 2. lookup in set  O(1), in list O(n)

    #  You don't need:
    #    - Index positions.
    #    - Duplicate action names.
    #    - A specific ordering.
    
    # You only need to answer: Is this action supported by my executor?
   
    
    supported_actions = {                
        "coerce_numeric_with_quarantine",
        "review_missing_values",
        "review_duplicates",
        "review_business_rule_violations",
        "investigate_distribution_drift",
        "review_anomalous_records"
    }

    drift_columns_from_incidents = list(dict.fromkeys(
    incident["column"]
    for incident in incidents
    if incident.get("source") == "drift"
    and incident.get("column")         # Does it have a non-empty column value?
    ))


    # columns → A list of multiple column names.
    # column → One column name.
    # target_column → The primary column specified in your RecoveryAction Pydantic model.




#     {
#     "action_type": "review_missing_values",
#     "target_column": "age",                     # Both can be supplied by the LLM when generating the recovery action.
#     "parameters": {
#         "column": "age"                         # Both can be supplied by the LLM when generating the recovery action.
#     }
# }

    #  action_columns() function does one job :-It identifies which columns a recovery action should work on,
    #  validates them, removes duplicates, and returns a clean list of column names

    def action_columns(action, params):
        columns = params.get("columns")     # This tries to retrieve the "columns" for multiple columns value from the params dictionary. if it fails its falls back to "column" or "targetcolumn"

        if columns is not None and not isinstance(columns, list):
            raise ValueError("Action columns must be a list.")

        if not columns:
            column = params.get("column") or action.get("target_column")
            columns = [column] if column is not None else []
 
        if any(not isinstance(column, str) for column in columns):        #This condition checks whether every column name inside columns is a string
            raise ValueError("Action columns must contain column names.")

        columns = list(dict.fromkeys(columns))  #This line removes duplicate column names from the columns list while preserving their original order

        for column in columns:
            if column not in df.columns:
                raise ValueError(f"Unknown column: {column}")

        return columns


    # The set_flag() function creates or updates a Boolean flag column 
    # in your recovered DataFrame to identify specific rows that need attention.

    def set_flag(name, values):
        # name: Name of the flag column to create
        # values: Boolean values indicating which rows should be flagged

        if name in df.columns:
            raise ValueError(
                f"Cannot overwrite original column with recovery flag: {name}"
            )

        values = pd.Series(values, index=df.index, dtype=bool) # This line converts the supplied values into a Pandas Series
        if name in recovered.columns:                               # This checks whether the flag column already exists in the recovered DataFrame
            recovered[name] = recovered[name].astype(bool) | values
        else:
            recovered[name] = values

    #   add_flagged_value() :-Its job is to count how many values were flagged for each column and 
    #                         update the flagged_values dictionary.       

    def add_flagged_value(name, count):
        # name: Column name
        # count: Number of values flagged in that column
        flagged_values[name] = flagged_values.get(name, 0) + int(count)

    for action in recovery_plan.get("actions", []):

        if not isinstance(action, dict):
            raise ValueError("Recovery actions must be objects.")

        if action.get("requires_human_approval") is not True:
            raise PermissionError("Action lacks human approval.")

        action_type = action.get("action_type")
        if not isinstance(action_type, str) or action_type not in supported_actions:
            raise ValueError(f"Unsupported action: {action_type}")

        params = action.get("parameters") or {}
        if not isinstance(params, dict):
            raise ValueError("Action parameters must be an object.")

        columns = action_columns(action, params)

        # coerce_numeric_with_quarantine :- converting a column into numeric values while preserving 
        #                                  and flagging values that cannot be converted.

        if action_type == "coerce_numeric_with_quarantine":

            if not columns:
                raise ValueError("Numeric conversion requires at least one column.")

            #  column = "age"
            # original_column = "age_original" age_original preserves the original values
            # quarantine_column = "age_quarantined"   age_quarantined identifies values that could not be converted
            
            for column in columns:
                original = df[column].copy()
                converted = pd.to_numeric(original, errors="coerce")
                original_column = f"{column}_original"
                quarantine_column = f"{column}_quarantined"


                if original_column in df.columns or quarantine_column in df.columns:
                    raise ValueError(
                        f"Recovery output column already exists for {column}."
                    )

                # Store the original and converted values
                recovered[original_column] = original           # that deep copy of original  data frame 
                recovered[column] = converted

                # original.notna() :- Returns True wherever the original value isn't missing
                # converted.isna() :- Returns True wherever the converted value is missing it will look  "Nan" and say its missing 
                invalid_values = original.notna() & converted.isna()  # Identify values that failed conversion
                set_flag(quarantine_column, invalid_values)

                # its from execute_recovery()
                corrected_values[column] = int(              # It updates a Python dictionar  and Count successfully converted values
                    (original.notna() & converted.notna()).sum()
                )
                add_flagged_value(
                    f"unconvertible_{column}_values", invalid_values.sum()
                )

        # It identifies missing values, flags their locations, counts them, and sends them for manual review.

        elif action_type == "review_missing_values":

            if not columns:      # Find columns containing missing values
                columns = [
                    column for column in df.columns
                    if df[column].isna().any()   # .any() checks whether at least one value is missing in that column
                ]

            missing_count = 0
            for col in columns:
                missing = df[col].isna()                # This creates a Boolean Series indicating which rows have missing values.
                                                        #  missing = [False, True, False, False]
                set_flag(f"recovery_missing_{col}", missing)   # It creates a Boolean column in recovered
                add_flagged_value(f"missing_{col}", missing.sum())   
                missing_count += int(missing.sum())

            if missing_count:
                manual_reviews.append(
                    "Review flagged missing values; no values were imputed "
                    "and no rows were deleted."
                )

        #   Its purpose is to identify every row that belongs to a duplicate group, 
        #  flag those rows in the recovered DataFrame, and count how many rows have been flagged
        
        elif action_type == "review_duplicates":

            duplicate_records = df.duplicated(keep=False)   # keep = False :- All duplicates flagged as True
            set_flag("recovery_duplicate_flag", duplicate_records)
            add_flagged_value("duplicate_record_rows_flagged", duplicate_records.sum())

            duplicate_ids = pd.Series(False, index=df.index)
            if "transaction_id" in df.columns:                             # transaction_id is hardcoded
                duplicate_ids = df["transaction_id"].duplicated(keep=False)
                set_flag("recovery_duplicate_id_flag", duplicate_ids)
                add_flagged_value("duplicate_transaction_id_rows_flagged",duplicate_ids.sum())

            if duplicate_records.any() or duplicate_ids.any():
                manual_reviews.append(
                    "Review duplicate records and transaction IDs; "
                    "none were deleted."
                )

        # Its job is to select the columns that need business-rule validation.

        # age , purchase_amount :- these column names are hardcoded Because your project defines specific business rules for them
        
        elif action_type == "review_business_rule_violations":

            #like if there is no columns we give it and it llm gives it we checkit

            if not columns:
                columns = [                                           # Select relevant columns
                    column for column in ("purchase_amount", "age")
                    if column in df.columns
                ]

            for column in columns:
                if column not in ("purchase_amount", "age"):
                    raise ValueError(
                        f"Unsupported business-rule column: {column}"
                    )

                values = pd.to_numeric(df[column], errors="coerce")
                if column == "purchase_amount":
                    violations = values < 0
                    flag_name = "recovery_negative_purchase_amount_flag"
                    issue = "negative_purchase_amounts"
                else:
                    violations = (values < 0) | (values > 120)
                    flag_name = "recovery_invalid_age_flag"
                    issue = "invalid_ages"

                set_flag(flag_name, violations)
                count = int(violations.sum())
                add_flagged_value(issue, count)

                # negative_purchase_amounts  get converts to   negative purchase amounts
                if count:
                    manual_reviews.append(
                        f"Review {count} {issue.replace('_', ' ')}; "   # The .replace() method replaces underscores with space
                        "none were corrected."
                    )

         # Its purpose is to record that distribution drift needs further investigation.
         # It deliberately does not modify the dataset or attempt to correct the distribution.           

       
        elif action_type == "investigate_distribution_drift":

            

            drift_columns = columns or drift_columns_from_incidents
            for column in drift_columns:
                manual_reviews.append(
                    f"Distribution drift investigation required for {column}; "
                    "the distribution was not modified."
                )
          
        # Its purpose is to retrieve the row indices of records identified as anomalies
        #  so they can be flagged for manual investigation

        # Anomaly detection says, "This entire row looks unusual.

        elif action_type == "review_anomalous_records":

            rows =  params.get("row_indices",
                        params.get("rows",
                            params.get("anomalous_rows", [])
                        )
                    )

            # It checks three possible parameter names, in this priority order:
            # 1. "row_indices"  LLM provides row_indices
            # 2. "rows"          LLM provides rows
            # 3. "anomalous_rows"   LLM provides anomalous_rows


            if not isinstance(rows, list):
                raise ValueError("Anomaly row indices must be a list.")

            if any(                            # This block validates the row indices supplied for anomaly review
                not isinstance(row, Integral)  # Integral comes from Python's numbers module :- 5 True and 5.5 False
                or isinstance(row, bool)       # This explicitly rejects Boolean values.
                or row not in df.index         # Checks whether the supplied row index actually exists in the DataFrame
                for row in rows
            ):
                raise ValueError("Invalid anomaly row index.")

            anomaly_flags = df.index.isin(rows)  # This creates a Boolean array indicating which DataFrame index labels are present in rows
            # df.index = [0, 1, 2, 3, 4]
            # rows = [1, 3]
            # [False, True, False, True, False]

            set_flag("recovery_anomaly_flag", anomaly_flags)
            add_flagged_value("anomalous_records", anomaly_flags.sum())
            if anomaly_flags.any():
                manual_reviews.append(
                    f"Review {int(anomaly_flags.sum())} anomalous record "
                    "indices; none were deleted."
                )

        applied_actions.append(action_type)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    recovered.to_csv(output_path, index=False)            # Saves the modified DataFrame into a CSV file.

    return {
        "status": "completed",
        "recovered_file": str(output_path),
        "original_preserved": True,
        "actions_applied": len(applied_actions),
        "corrected_values": corrected_values,
        "flagged_values": flagged_values,
        "manual_reviews": manual_reviews
    }
