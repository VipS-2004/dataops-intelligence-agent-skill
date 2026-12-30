
import json

import numpy as np
import pandas as pd
import pytest

from tools.anomaly_detection import detect_anomalies


# --------------------------------------------------
# 1. Basic anomaly detection
# --------------------------------------------------

def test_detect_anomalies_returns_expected_structure():
    df = pd.DataFrame({
        "age": [22, 25, 28, 30, 32, 35, 40, 45, 50, 150],
        "income": [25000, 30000, 35000, 40000, 42000,
                   45000, 50000, 55000, 60000, 900000]
    })

    result = detect_anomalies(df)

    assert isinstance(result, dict)

    expected_keys = {
        "features_used",
        "total_records",
        "anomaly_count",
        "anomaly_rate",
        "contamination",
        "imputation_summary",
        "anomalies",
        "warning"
    }

    assert expected_keys.issubset(result.keys())
    assert result["total_records"] == 10
    assert result["anomaly_count"] > 0
    assert result["anomaly_rate"] > 0


def test_detect_anomalies_uses_numeric_features():
    df = pd.DataFrame({
        "age": range(20, 30),
        "income": range(30000, 40000, 1000),
        "category": ["A", "B"] * 5
    })

    result = detect_anomalies(df)

    assert "age" in result["features_used"]
    assert "income" in result["features_used"]
    assert "category" not in result["features_used"]


# --------------------------------------------------
# 2. Feature selection
# --------------------------------------------------

def test_custom_numeric_threshold():
    df = pd.DataFrame({
        "age": [20, 25, 30, 35, 40, 45, None, None, None, None],
        "income": range(10, 20)
    })

    result = detect_anomalies(
        df,
        min_numeric_ratio=0.5
    )

    assert "age" in result["features_used"]
    assert "income" in result["features_used"]


def test_column_below_numeric_threshold_is_excluded():
    df = pd.DataFrame({
        "age": [20, 25, 30, 35, 40, None, None, None, None, None],
        "income": range(10, 20)
    })

    result = detect_anomalies(
        df,
        min_numeric_ratio=0.8
    )

    assert "age" not in result["features_used"]
    assert "income" in result["features_used"]


def test_exclude_columns():
    df = pd.DataFrame({
        "customer_id": range(100, 110),
        "age": range(20, 30),
        "income": range(30000, 40000, 1000)
    })

    result = detect_anomalies(
        df,
        exclude_columns=["customer_id"]
    )

    assert "customer_id" not in result["features_used"]
    assert "age" in result["features_used"]
    assert "income" in result["features_used"]


def test_excluding_all_numeric_columns_raises_error():
    df = pd.DataFrame({
        "age": range(20, 30),
        "income": range(30000, 40000, 1000)
    })

    with pytest.raises(ValueError, match="No suitable numerical columns"):
        detect_anomalies(
            df,
            exclude_columns=["age", "income"]
        )


# --------------------------------------------------
# 3. Missing values and imputation
# --------------------------------------------------

def test_missing_values_are_imputed():
    df = pd.DataFrame({
        "age": [20, 25, 30, 35, 40, 45, 50, 55, None, 100],
        "income": [20000, 25000, 30000, 35000, 40000,
                   45000, 50000, 55000, 60000, 900000]
    })

    result = detect_anomalies(df)

    assert result["imputation_summary"]["age"] == 1


def test_no_missing_values_returns_empty_imputation_summary():
    df = pd.DataFrame({
        "age": range(20, 30),
        "income": range(30000, 40000, 1000)
    })

    result = detect_anomalies(df)

    assert result["imputation_summary"] == {}


def test_infinite_values_are_treated_as_missing():
    df = pd.DataFrame({
        "age": [20, 25, 30, 35, 40, 45, 50, 55, np.inf, 100],
        "income": range(30000, 40000, 1000)
    })

    result = detect_anomalies(df)

    assert result["imputation_summary"]["age"] == 1


# --------------------------------------------------
# 4. Constant columns
# --------------------------------------------------

def test_constant_columns_are_removed():
    df = pd.DataFrame({
        "age": range(20, 30),
        "income": range(30000, 40000, 1000),
        "country_code": [91] * 10
    })

    result = detect_anomalies(df)

    assert "country_code" not in result["features_used"]


def test_all_constant_columns_raise_error():
    df = pd.DataFrame({
        "age": [25] * 10,
        "income": [30000] * 10
    })

    with pytest.raises(ValueError, match="No useful numerical features"):
        detect_anomalies(df)


# --------------------------------------------------
# 5. Input validation
# --------------------------------------------------

def test_non_dataframe_input_raises_error():
    with pytest.raises(TypeError):
        detect_anomalies([1, 2, 3])


def test_empty_dataframe_raises_error():
    with pytest.raises(ValueError, match="at least 8 records"):
        detect_anomalies(pd.DataFrame())


def test_small_dataset_raises_error():
    df = pd.DataFrame({
        "age": range(7),
        "income": range(100, 107)
    })

    with pytest.raises(ValueError, match="at least 8 records"):
        detect_anomalies(df)


@pytest.mark.parametrize(
    "contamination",
    [0, -0.1, 0.6, np.nan, np.inf, True, "0.1"]
)
def test_invalid_contamination_raises_error(contamination):
    df = pd.DataFrame({
        "age": range(20, 30),
        "income": range(30000, 40000, 1000)
    })

    with pytest.raises(ValueError):
        detect_anomalies(df, contamination=contamination)


@pytest.mark.parametrize(
    "ratio",
    [-0.1, 1.1, np.nan, np.inf, True, "0.8"]
)
def test_invalid_numeric_ratio_raises_error(ratio):
    df = pd.DataFrame({
        "age": range(20, 30),
        "income": range(30000, 40000, 1000)
    })

    with pytest.raises(ValueError):
        detect_anomalies(df, min_numeric_ratio=ratio)


def test_invalid_exclude_columns_type_raises_error():
    df = pd.DataFrame({
        "age": range(20, 30),
        "income": range(30000, 40000, 1000)
    })

    with pytest.raises(TypeError):
        detect_anomalies(df, exclude_columns="age")


def test_missing_excluded_column_raises_error():
    df = pd.DataFrame({
        "age": range(20, 30),
        "income": range(30000, 40000, 1000)
    })

    with pytest.raises(ValueError, match="Excluded columns not found"):
        detect_anomalies(df, exclude_columns=["unknown"])


def test_duplicate_dataframe_columns_raise_error():
    df = pd.DataFrame(
        [[20, 30000]] * 10,
        columns=["age", "age"]
    )

    with pytest.raises(ValueError, match="duplicate column names"):
        detect_anomalies(df)


# --------------------------------------------------
# 6. Original row preservation and indexes
# --------------------------------------------------

def test_anomaly_values_preserve_original_data():
    df = pd.DataFrame({
        "age": [20, 22, 24, 26, 28, 30, 32, 34, 36, 150],
        "income": [20000, 22000, 24000, 26000, 28000,
                   30000, 32000, 34000, 36000, 900000]
    })

    result = detect_anomalies(df, contamination=0.1)

    for anomaly in result["anomalies"]:
        position = anomaly["row_position"]

        assert anomaly["values"]["age"] == df.iloc[position]["age"]
        assert anomaly["values"]["income"] == df.iloc[position]["income"]


def test_duplicate_indexes_preserve_row_positions():
    df = pd.DataFrame({
        "age": [20, 22, 24, 26, 28, 30, 32, 34, 36, 150],
        "income": [20000, 22000, 24000, 26000, 28000,
                   30000, 32000, 34000, 36000, 900000]
    })

    df.index = [0, 1, 1, 2, 2, 3, 3, 4, 4, 5]

    result = detect_anomalies(df)

    for anomaly in result["anomalies"]:
        assert isinstance(anomaly["row_position"], int)
        assert anomaly["row_index"] == df.index[anomaly["row_position"]]


# --------------------------------------------------
# 7. Output validation
# --------------------------------------------------

def test_anomaly_scores_are_finite():
    df = pd.DataFrame({
        "age": range(20, 30),
        "income": range(30000, 40000, 1000)
    })

    result = detect_anomalies(df)

    for anomaly in result["anomalies"]:
        assert np.isfinite(anomaly["anomaly_score"])


def test_anomaly_rate_is_correct():
    df = pd.DataFrame({
        "age": range(20, 30),
        "income": range(30000, 40000, 1000)
    })

    result = detect_anomalies(df)

    expected_rate = (
        result["anomaly_count"] / result["total_records"]
    )

    assert result["anomaly_rate"] == expected_rate


def test_small_dataset_warning():
    df = pd.DataFrame({
        "age": range(20, 30),
        "income": range(30000, 40000, 1000)
    })

    result = detect_anomalies(df)

    assert result["warning"] is not None


def test_large_dataset_has_no_small_dataset_warning():
    df = pd.DataFrame({
        "age": range(20, 120),
        "income": range(30000, 30100)
    })

    result = detect_anomalies(df)

    assert result["warning"] is None


def test_output_is_json_serializable():
    df = pd.DataFrame({
        "age": range(20, 30),
        "income": range(30000, 40000, 1000)
    })

    result = detect_anomalies(df)

    serialized = json.dumps(result, allow_nan=False)

    assert isinstance(serialized, str)
