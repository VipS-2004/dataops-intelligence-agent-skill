import json
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from langchain_core.messages import SystemMessage, HumanMessage
from tools.llm_client import get_llm



class RootCauseHypothesis(BaseModel):  # Root Cause Hypothesis is a Pydantic data model, which defines how one hypothesis should look
    related_issues: list[str] = Field(
        description="Incident types related to this hypothesis"
    )

    likely_cause: str = Field(
        description="A plausible explanation for the observed issues"
    )

    supporting_evidence: list[str] = Field(
        description="Specific evidence from the supplied incidents"
    )

    confidence: Literal["low", "medium", "high"] = Field(
        description="Confidence based on the available evidence"
    )

    severity: Literal["low", "medium", "high", "critical"] = Field(     # How badly could the problem affect the data?
        description="Potential impact on data reliability"
    )

    recommended_checks: list[str] = Field(                                            # What should the user do?
        description="Checks an engineer should perform to verify this hypothesis"
    )


class RootCauseReport(BaseModel):
    overall_assessment: str = Field(                                       # What is the overall condition of this dataset?
        description="Overall assessment of the dataset's reliability"
    )

    hypotheses: list[RootCauseHypothesis] = Field(         # We can have multiple hypotheses in this list.
        description="Grouped root-cause hypotheses"        # Each hypothesis follows the structure of RootCauseHypothesis.
    )

    data_limitations: list[str] = Field(             # This stores limitations that could affect the accuracy of the investigation.
        description="Limitations that affect the reliability of this investigation"
    )

    # Why is this useful? (data_limitation)

    # Because an LLM should acknowledge what it cannot determine from the available data.



    # - field_validator: Register a custom validation function.
    # - "hypotheses": Apply it specifically to the hypotheses field.
    # - mode="before": Execute this function before Pydantic checks whether the value matches list[RootCauseHypothesis].


    #This handles both cases:
    # - If the LLM returns a list, it passes through unchanged.
    # - If the LLM returns a JSON string, it gets parsed into a Python list before validation.

    #  Pydantic will then validate each hypothesis against your existing schema.


    @field_validator("hypotheses", mode="before")
    @classmethod
    def parse_hypotheses(cls, value):             # cls: Refers to RootCauseReport  value: The incoming value of the hypotheses field
            if isinstance(value, str):             # Is the incoming hypotheses value a string? ..if llm gives a str
                return json.loads(value)           # json.loads() takes a JSON-formatted string and deserializes it into a Python object.
            return value   

                                            #   print(type(result))
                                            #   # <class 'list'>

                                            #  print(type(result[0])) 
                                            #  # <class 'dict'> 
    




def investigate_root_cause(incidents: list[dict], incident_summary: dict) -> dict:    #The -> dict indicates that the function is expected to return a dictionary.

    if not incidents:
        return {
            "overall_assessment": "No incidents detected.",
            "hypotheses": [],
            "data_limitations": []
        }

    llm = get_llm()

    structured_llm = llm.with_structured_output(
        RootCauseReport,                        # This is where we tell LangChain which Pydantic schema the LLM's output must follow.
        method="function_calling"
    )

    system_prompt = """
    You are a senior data reliability engineer investigating data pipeline incidents.

    Analyze the supplied incident information and produce root-cause hypotheses.

    Rules:
    1. Use only the evidence supplied in the input.
    2. Never present a hypothesis as a confirmed cause.
    3. Group related incidents when they may share a cause.
    4. Do not count overlapping findings as independent problems.
    5. Explain which evidence supports each hypothesis.
    6. Consider missing values, invalid values, type mismatches,
       distribution drift, and  statistical anomalies.
    7. Mention small sample sizes and data quality issues as limitations.
    8. Do not invent dataset details.
    9. Recommend investigation checks, not automatic data modifications.
    10. Use only these exact values: confidence must be low, medium, or high;
        severity must be low, medium, high, or critical. Do not combine labels.
    """

    # This is where we actually provide the data to the LLM.

    human_prompt = f"""
    Investigate these DataOps findings.

    Incident summary:
    {json.dumps(incident_summary, indent=2)}

    Individual incidents:
    {json.dumps(incidents, indent=2)}

    Return your structured root-cause investigation.
    """

    result = structured_llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt)
    ])

    return result.model_dump()