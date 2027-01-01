
import json
from unittest.mock import MagicMock, patch

import pytest

from tools.root_cause import (
    RootCauseHypothesis,
    RootCauseReport,
    investigate_root_cause,
    validate_investigation_inputs,
    create_fallback_report
)


# --------------------------------------------------
# 1. Test Pydantic schemas
# --------------------------------------------------

def test_valid_root_cause_hypothesis():
    hypothesis = RootCauseHypothesis(
        related_issues=["schema_mismatch", "invalid_values"],
        likely_cause="Upstream schema changes",
        supporting_evidence=["income column contains string values"],
        confidence="medium",
        severity="high",
        recommended_checks=["Inspect upstream schema changes"]
    )

    assert hypothesis.confidence == "medium"
    assert hypothesis.severity == "high"


def test_invalid_confidence_is_rejected():
    with pytest.raises(ValueError):
        RootCauseHypothesis(
            related_issues=["schema_mismatch"],
            likely_cause="Upstream schema changes",
            supporting_evidence=["Type mismatch detected"],
            confidence="very_high",
            severity="high",
            recommended_checks=["Inspect source"]
        )


def test_invalid_severity_is_rejected():
    with pytest.raises(ValueError):
        RootCauseHypothesis(
            related_issues=["schema_mismatch"],
            likely_cause="Upstream schema changes",
            supporting_evidence=["Type mismatch detected"],
            confidence="medium",
            severity="extreme",
            recommended_checks=["Inspect source"]
        )


def test_extra_hypothesis_fields_are_rejected():
    with pytest.raises(ValueError):
        RootCauseHypothesis(
            related_issues=["schema_mismatch"],
            likely_cause="Upstream schema changes",
            supporting_evidence=["Type mismatch detected"],
            confidence="medium",
            severity="high",
            recommended_checks=["Inspect source"],
            unexpected_field="unexpected"
        )


def test_hypotheses_json_string_is_parsed():
    hypotheses = [
        {
            "related_issues": ["schema_mismatch"],
            "likely_cause": "Upstream schema changes",
            "supporting_evidence": ["income contains strings"],
            "confidence": "medium",
            "severity": "high",
            "recommended_checks": ["Inspect upstream schema"]
        }
    ]

    report = RootCauseReport(
        overall_assessment="Dataset has schema issues",
        hypotheses=json.dumps(hypotheses),
        data_limitations=[]
    )

    assert len(report.hypotheses) == 1
    assert report.hypotheses[0].likely_cause == "Upstream schema changes"


def test_invalid_hypotheses_json_string_is_rejected():
    with pytest.raises(ValueError, match="valid JSON"):
        RootCauseReport(
            overall_assessment="Investigation",
            hypotheses="invalid json",
            data_limitations=[]
        )


# --------------------------------------------------
# 2. Input validation
# --------------------------------------------------

def test_valid_investigation_inputs():
    incidents = [
        {"type": "schema_mismatch", "column": "income"}
    ]

    summary = {
        "total_incidents": 1
    }

    validate_investigation_inputs(incidents, summary)


def test_incidents_must_be_list():
    with pytest.raises(TypeError, match="incidents must be a list"):
        validate_investigation_inputs(
            {"type": "schema_mismatch"},
            {}
        )


def test_incident_summary_must_be_dictionary():
    with pytest.raises(TypeError, match="incident_summary"):
        validate_investigation_inputs(
            [],
            []
        )


def test_each_incident_must_be_dictionary():
    with pytest.raises(TypeError, match="must be a dictionary"):
        validate_investigation_inputs(
            [{"type": "schema_mismatch"}, "invalid"],
            {}
        )


def test_non_json_serializable_incident_is_rejected():
    incidents = [
        {"value": object()}
    ]

    with pytest.raises(ValueError, match="JSON-serializable"):
        validate_investigation_inputs(incidents, {})


def test_non_finite_values_are_rejected():
    incidents = [
        {"value": float("nan")}
    ]

    with pytest.raises(ValueError, match="JSON-serializable"):
        validate_investigation_inputs(incidents, {})


# --------------------------------------------------
# 3. Empty incident handling
# --------------------------------------------------

def test_empty_incidents_return_without_llm_call():

    with patch("tools.root_cause.get_llm") as mock_llm:

        result = investigate_root_cause(
            incidents=[],
            incident_summary={}
        )

        mock_llm.assert_not_called()

    assert result["overall_assessment"] == "No incidents detected."
    assert result["hypotheses"] == []
    assert result["data_limitations"] == []
    assert result["investigation_status"] == "completed"


# --------------------------------------------------
# 4. Successful LLM investigation
# --------------------------------------------------

def test_successful_root_cause_investigation():

    incidents = [
        {
            "type": "schema_mismatch",
            "column": "income",
            "expected": "float",
            "actual": "string"
        }
    ]

    summary = {
        "total_incidents": 1
    }

    expected_report = RootCauseReport(
        overall_assessment="Dataset has a schema inconsistency.",
        hypotheses=[
            RootCauseHypothesis(
                related_issues=["schema_mismatch"],
                likely_cause="Upstream schema change",
                supporting_evidence=[
                    "income expected float but actual string"
                ],
                confidence="medium",
                severity="high",
                recommended_checks=[
                    "Inspect upstream schema changes"
                ]
            )
        ],
        data_limitations=[
            "Only one schema issue was supplied"
        ]
    )

    mock_structured_llm = MagicMock()
    mock_structured_llm.invoke.return_value = expected_report

    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured_llm

    with patch(
        "tools.root_cause.get_llm",
        return_value=mock_llm
    ):

        result = investigate_root_cause(
            incidents,
            summary
        )

    assert result["investigation_status"] == "completed"
    assert result["overall_assessment"] == expected_report.overall_assessment
    assert len(result["hypotheses"]) == 1

    mock_llm.with_structured_output.assert_called_once()


def test_llm_returns_dictionary_instead_of_pydantic_model():

    expected_report = {
        "overall_assessment": "Schema inconsistency detected.",
        "hypotheses": [],
        "data_limitations": []
    }

    mock_structured_llm = MagicMock()
    mock_structured_llm.invoke.return_value = expected_report

    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured_llm

    with patch(
        "tools.root_cause.get_llm",
        return_value=mock_llm
    ):

        result = investigate_root_cause(
            [{"type": "schema_mismatch"}],
            {"total_incidents": 1}
        )

    assert result["investigation_status"] == "completed"
    assert result["overall_assessment"] == "Schema inconsistency detected."


# --------------------------------------------------
# 5. LLM failure handling
# --------------------------------------------------

def test_llm_initialization_failure_returns_fallback():

    with patch(
        "tools.root_cause.get_llm",
        side_effect=ValueError("API key missing")
    ):

        result = investigate_root_cause(
            [{"type": "schema_mismatch"}],
            {"total_incidents": 1}
        )

    assert result["investigation_status"] == "failed"
    assert result["hypotheses"] == []
    assert "API key missing" in result["data_limitations"][1]


def test_llm_invocation_failure_returns_fallback():

    mock_structured_llm = MagicMock()
    mock_structured_llm.invoke.side_effect = RuntimeError(
        "LLM service unavailable"
    )

    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured_llm

    with patch(
        "tools.root_cause.get_llm",
        return_value=mock_llm
    ):

        result = investigate_root_cause(
            [{"type": "schema_mismatch"}],
            {"total_incidents": 1}
        )

    assert result["investigation_status"] == "failed"
    assert "LLM service unavailable" in result["data_limitations"][1]


def test_invalid_llm_output_returns_fallback():

    mock_structured_llm = MagicMock()
    mock_structured_llm.invoke.return_value = {
        "overall_assessment": "Investigation",
        "hypotheses": [
            {
                "related_issues": ["schema_mismatch"],
                "likely_cause": "Unknown",
                "supporting_evidence": [],
                "confidence": "invalid",
                "severity": "high",
                "recommended_checks": []
            }
        ],
        "data_limitations": []
    }

    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured_llm

    with patch(
        "tools.root_cause.get_llm",
        return_value=mock_llm
    ):

        result = investigate_root_cause(
            [{"type": "schema_mismatch"}],
            {"total_incidents": 1}
        )

    assert result["investigation_status"] == "failed"
    assert result["hypotheses"] == []


# --------------------------------------------------
# 6. Fallback report
# --------------------------------------------------

def test_fallback_report_structure():

    result = create_fallback_report("API unavailable")

    assert result["investigation_status"] == "failed"
    assert result["hypotheses"] == []
    assert len(result["data_limitations"]) == 2
    assert "API unavailable" in result["data_limitations"][1]


# --------------------------------------------------
# 7. JSON serialization
# --------------------------------------------------

def test_successful_report_is_json_serializable():

    expected_report = RootCauseReport(
        overall_assessment="Dataset investigation completed.",
        hypotheses=[],
        data_limitations=[]
    )

    mock_structured_llm = MagicMock()
    mock_structured_llm.invoke.return_value = expected_report

    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured_llm

    with patch(
        "tools.root_cause.get_llm",
        return_value=mock_llm
    ):

        result = investigate_root_cause(
            [{"type": "schema_mismatch"}],
            {"total_incidents": 1}
        )

    serialized = json.dumps(result, allow_nan=False)

    assert isinstance(serialized, str)
