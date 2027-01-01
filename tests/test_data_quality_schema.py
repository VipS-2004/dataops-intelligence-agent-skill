import pandas as pd
import pytest

from tools.data_quality import analyze_data_quality
from tools.schema_validation import validate_schema


def test_transaction_dataset_backward_compatible_and_domain_rules():
    df = pd.read_csv("data/current.csv")
    rules = {
        "age": {"type": "numeric_range", "min": 0, "max": 120},
        "purchase_amount": {"type": "non_negative"},
        "transaction_id": {"type": "unique"},
    }
    result = analyze_data_quality(df, rules=rules)

    assert result["missing_values"]["age"] == 2
    assert result["duplicate_records"] == 1
    assert "duplicate_transaction_ids" in result
    violations = result["business_rules"]["violations"]
    assert any(v["column"] == "age" and v["count"] == 1 for v in violations)
    assert any(v["column"] == "purchase_amount" and v["count"] == 1 for v in violations)


def test_temperature_humidity_pressure_generic_checks():
    df = pd.DataFrame({
        "temperature": [20.1, 21.2, None],
        "humidity": [50, 51, 52],
        "pressure": [1012.0, 1011.5, 1011.5],
    })
    result = analyze_data_quality(df)
    assert result["missing_values"]["temperature"] == 1
    assert "humidity" not in result["constant_columns"]
    assert set(result["column_statistics"]) == {"temperature", "humidity", "pressure"}


def test_inventory_generic_checks():
    df = pd.DataFrame({
        "sku": ["A1", "A2", "A1"],
        "quantity": [10, 0, 10],
        "supplier": ["North", "North", "North"],
    })
    result = analyze_data_quality(df)
    assert result["duplicate_records"] == 1
    assert result["constant_columns"] == ["supplier"]
    assert result["missing_values"]["sku"] == 0


def test_missing_values_and_empty_column():
    df = pd.DataFrame({"value": [1, None, 3], "empty": [None, None, None]})
    result = analyze_data_quality(df)
    assert result["missing_values"] == {"value": 1, "empty": 3}
    assert result["empty_columns"] == ["empty"]


def test_mixed_type_schema_reports_conversion_details():
    df = pd.DataFrame({"value": ["10", "20", "unknown", 30.5]})
    result = validate_schema(df, {"value": "float"})
    mismatch = result["type_mismatches"][0]
    assert result["is_valid"] is False
    assert mismatch["already_correct_count"] == 1
    assert mismatch["convertible_count"] == 2
    assert mismatch["invalid_count"] == 1
    assert "unknown" in mismatch["invalid_values"]


def test_duplicate_records_and_unique_rule():
    df = pd.DataFrame({"id": ["A", "A", "B"], "x": [1, 1, 2]})
    result = analyze_data_quality(df, rules={"id": {"type": "unique"}})
    assert result["duplicate_records"] == 1
    violation = result["business_rules"]["violations"][0]
    assert violation["rule"] == "unique"
    assert violation["count"] == 2


def test_duplicate_transaction_ids_are_counted():
    df = pd.DataFrame({
        "transaction_id": ["A", "B", "A", "C", "B"],
        "amount": [10, 20, 30, 40, 50],
    })

    result = analyze_data_quality(df)

    assert result["duplicate_transaction_ids"] == 2


def test_numeric_range_and_non_negative_rules():
    df = pd.DataFrame({"age": [-1, 20, 121], "amount": [-5, 0, 10]})
    result = analyze_data_quality(df, rules={
        "age": {"type": "numeric_range", "min": 0, "max": 120},
        "amount": {"type": "non_negative"},
    })
    violations = {v["column"]: v["count"] for v in result["business_rules"]["violations"]}
    assert violations == {"age": 2, "amount": 1}


def test_missing_columns_referenced_by_rules_are_reported():
    df = pd.DataFrame({"other": [1, 2]})
    result = analyze_data_quality(df, rules={"temperature": {"type": "non_negative"}})
    assert result["business_rules"]["missing_rule_columns"] == ["temperature"]
    assert result["business_rules"]["is_valid"] is False


def test_schema_supported_types_nullable_and_empty_columns():
    df = pd.DataFrame({
        "integer": [1, 2, None],
        "float": [1.5, "2.5", None],
        "string": ["a", "b", None],
        "boolean": [True, False, None],
        "datetime": pd.to_datetime(["2026-01-01", "2026-01-02", None]),
        "empty": [None, None, None],
    })
    result = validate_schema(df, {
        "integer": {"type": "integer", "nullable": True},
        "float": "float",
        "string": "string",
        "boolean": "boolean",
        "datetime": "datetime",
        "empty": {"type": "string", "nullable": True},
    })
    assert result["is_valid"] is True


def test_nullable_false_and_mixed_string_column():
    df = pd.DataFrame({"required": ["a", None, "c"], "mixed": ["a", 1, "b"]})
    result = validate_schema(df, {
        "required": {"type": "string", "nullable": False},
        "mixed": "string",
    })
    assert result["is_valid"] is False
    assert {m["column"] for m in result["type_mismatches"]} == {"required", "mixed"}


def test_missing_duplicates_and_constant_columns_are_findings_not_failures():
    df = pd.DataFrame({"missing": [None, None], "duplicate": [1, 1], "constant": [5, 5]})
    result = analyze_data_quality(df)
    assert result["missing_values"]["missing"] == 2
    assert result["duplicate_records"] == 1
    assert "constant" in result["constant_columns"]
    assert result["is_valid"] is True


def test_explicit_numeric_object_column_detects_non_numeric_values():
    df = pd.DataFrame({"reading": ["10", "bad", "12.5"]})
    result = analyze_data_quality(df, numeric_columns=["reading"])
    assert result["non_numeric_values"]["reading"]["count"] == 1
    assert result["is_valid"] is False


def test_numeric_looking_strings_in_object_column_schema_validation():
    df = pd.DataFrame({"value": ["10", "20.5", "bad"]})
    result = validate_schema(df, {"value": "float"})
    mismatch = result["type_mismatches"][0]
    assert mismatch["already_correct_count"] == 0
    assert mismatch["convertible_count"] == 2
    assert mismatch["invalid_count"] == 1


def test_unique_rule_counts_all_rows_and_ignores_nulls():
    df = pd.DataFrame({"id": ["A", "A", "B", None, None]})
    result = analyze_data_quality(df, rules={"id": {"type": "unique"}})
    violation = result["business_rules"]["violations"][0]
    assert violation["count"] == 2
    assert result["business_rules"]["unique_semantics"]["id"] == "ignore_nulls_count_duplicate_group_rows"


def test_invalid_business_rule_configurations():
    df = pd.DataFrame({"age": [20]})
    with pytest.raises(ValueError, match="min greater than max"):
        analyze_data_quality(df, rules={"age": {"type": "numeric_range", "min": 120, "max": 20}})
    with pytest.raises(ValueError, match="Unsupported"):
        analyze_data_quality(df, rules={"age": {"type": "unknown"}})
    with pytest.raises(ValueError, match="must be numeric"):
        analyze_data_quality(df, rules={"age": {"type": "numeric_range", "min": "zero"}})


def test_boolean_is_invalid_for_integer_column():
    df = pd.DataFrame({"value": [1, True, 3]})
    result = validate_schema(df, {"value": "integer"})
    mismatch = result["type_mismatches"][0]
    assert mismatch["already_correct_count"] == 2
    assert mismatch["invalid_count"] == 1
    assert mismatch["invalid_values"] == [True]


def test_all_null_nullable_and_non_nullable_columns():
    df = pd.DataFrame({"nullable": [None, None], "required": [None, None]})
    result = validate_schema(df, {
        "nullable": {"type": "float", "nullable": True},
        "required": {"type": "float", "nullable": False},
    })
    assert len(result["type_mismatches"]) == 1
    mismatch = result["type_mismatches"][0]
    assert mismatch["column"] == "required"
    assert mismatch["affected_row_count"] == 2


def test_duplicate_dataframe_column_names_are_rejected():
    df = pd.DataFrame([[1, 2]], columns=["value", "value"])
    with pytest.raises(ValueError, match="Duplicate DataFrame column names"):
        validate_schema(df, {"value": "integer"})


def test_datetime_format_and_ambiguous_values():
    df = pd.DataFrame({"date": ["13/01/2026", "31/12/2026", "2026-13-01"]})
    result = validate_schema(df, {"date": {"type": "datetime", "format": "%d/%m/%Y"}})
    mismatch = result["type_mismatches"][0]
    assert mismatch["convertible_count"] == 2
    assert mismatch["invalid_count"] == 1
    assert "2026-13-01" in mismatch["invalid_values"]


def test_schema_validation_does_not_modify_dataframe():
    df = pd.DataFrame({"value": ["10", "unknown"]})
    original = df.copy(deep=True)
    validate_schema(df, {"value": "float"})
    pd.testing.assert_frame_equal(df, original)


def test_analyze_rejects_duplicate_dataframe_column_names():
    df = pd.DataFrame([[1, 2]], columns=["value", "value"])
    with pytest.raises(ValueError, match="Duplicate DataFrame column names"):
        analyze_data_quality(df)


def test_nullable_schema_separates_invalid_and_null_violations():
    df = pd.DataFrame({"value": ["10", None, "bad"]})
    result = validate_schema(df, {"value": {"type": "float", "nullable": False}})
    mismatch = result["type_mismatches"][0]
    assert mismatch["invalid_count"] == 1
    assert mismatch["null_count"] == 1
    assert mismatch["null_violation_count"] == 1
    assert mismatch["invalid_row_indexes"] == [2]
    assert mismatch["null_row_indexes"] == [1]
    assert mismatch["affected_row_count"] == 2


def test_schema_validation_supports_duplicate_index_labels():
    df = pd.DataFrame({"value": ["10", "bad", "20"]}, index=[7, 7, 8])
    result = validate_schema(df, {"value": "float"})
    mismatch = result["type_mismatches"][0]
    assert mismatch["invalid_count"] == 1
    assert mismatch["invalid_row_indexes"] == [7]
    assert mismatch["convertible_count"] == 2


def test_non_finite_numeric_values_are_invalid_for_schema_and_quality():
    df = pd.DataFrame({
        "value": [1.0, float("inf"), "NaN", "Infinity", "2.5"]
    })
    schema_result = validate_schema(df, {"value": "float"})
    mismatch = schema_result["type_mismatches"][0]
    assert mismatch["already_correct_count"] == 1
    assert mismatch["convertible_count"] == 1
    assert mismatch["invalid_count"] == 3

    quality_result = analyze_data_quality(
        df,
        numeric_columns=["value"],
    )
    assert quality_result["non_numeric_values"]["value"]["count"] >= 3


def test_business_rules_are_safe_with_duplicate_indexes():
    df = pd.DataFrame({"amount": [-1, 5, -2]}, index=["duplicate", "duplicate", "third"])
    result = analyze_data_quality(
        df,
        rules={"amount": {"type": "non_negative"}},
    )
    violation = result["business_rules"]["violations"][0]
    assert violation["count"] == 2
    assert violation["row_indexes"] == ["duplicate", "third"]


def test_row_indexes_preserve_string_labels():
    df = pd.DataFrame({"value": ["bad", "ok"]}, index=["row-a", "row-b"])
    result = validate_schema(df, {"value": "float"})
    mismatch = result["type_mismatches"][0]
    assert mismatch["invalid_row_indexes"] == ["row-a", "row-b"]

    quality = analyze_data_quality(df, numeric_columns=["value"])
    assert quality["non_numeric_values"]["value"]["row_indexes"] == ["row-a", "row-b"]


def test_extremely_large_integer_values():
    huge = 10 ** 1000
    df = pd.DataFrame({"value": pd.Series([huge, "123", "1.5"], dtype=object)})
    result = validate_schema(df, {"value": "integer"})
    mismatch = result["type_mismatches"][0]
    assert mismatch["already_correct_count"] == 1
    assert mismatch["convertible_count"] == 1
    assert mismatch["invalid_count"] == 1


def test_nan_and_infinities_across_numeric_rules():
    df = pd.DataFrame({
        "value": [None, float("nan"), float("inf"), float("-inf"), "NaN", "Infinity", "-Infinity", 10.0],
    })
    schema_result = validate_schema(df, {"value": "float"})
    mismatch = schema_result["type_mismatches"][0]
    assert mismatch["null_count"] == 2
    assert mismatch["invalid_count"] == 5

    quality_result = analyze_data_quality(
        df,
        rules={"value": {"type": "non_negative"}},
    )
    violation = quality_result["business_rules"]["violations"][0]
    assert violation["count"] == 5


def test_non_numeric_values_uses_positions_with_duplicate_indexes():
    df = pd.DataFrame(
        {"reading": ["bad", 10, "also bad"]},
        index=["repeat", "repeat", "last"],
    )
    result = analyze_data_quality(df, numeric_columns=["reading"])
    finding = result["non_numeric_values"]["reading"]
    assert finding["count"] == 2
    assert finding["row_indexes"] == ["repeat", "last"]
    assert finding["values"] == ["bad", "also bad"]


@pytest.mark.parametrize("boundary", [float("nan"), float("inf"), float("-inf")])
def test_numeric_range_rejects_non_finite_configuration_boundaries(boundary):
    with pytest.raises(ValueError, match="must be finite"):
        analyze_data_quality(
            pd.DataFrame({"value": [1]}),
            rules={"value": {"type": "numeric_range", "min": boundary}},
        )


def test_numeric_range_accepts_large_integer_boundaries():
    boundary = 10 ** 1000
    df = pd.DataFrame({"value": pd.Series([boundary], dtype=object)})
    result = analyze_data_quality(
        df,
        rules={"value": {"type": "numeric_range", "min": boundary, "max": boundary}},
    )
    assert result["business_rules"]["violations"] == []
