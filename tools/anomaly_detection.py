
import math
import numbers

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def detect_anomalies(
    df,
    contamination=0.1,
    random_state=42,
    min_numeric_ratio=0.8,
    exclude_columns=None
):
    """
    Detect anomalous records using Isolation Forest.

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataset.

    contamination : float, default=0.1
        Expected proportion of anomalies. Must be in (0, 0.5].

    random_state : int, default=42
        Random seed for reproducibility.

    min_numeric_ratio : float, default=0.8
        Minimum proportion of valid numeric values required
        for a column to be selected.

    exclude_columns : list or tuple, optional
        Columns to exclude from anomaly detection.

    Returns
    -------
    dict
        Structured anomaly detection results.
    """

    # --------------------------------------------------
    # 1. Validate input
    # --------------------------------------------------

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")

    if df.empty or len(df) < 8:
        raise ValueError("Dataset must contain at least 8 records")

    if df.columns.has_duplicates:
        raise ValueError("Dataset contains duplicate column names")

    if (
        isinstance(contamination, bool)
        or not isinstance(contamination, numbers.Real)
        or not math.isfinite(contamination)
        or not 0 < contamination <= 0.5
    ):
        raise ValueError("Contamination must be between 0 and 0.5")

    if (
        isinstance(min_numeric_ratio, bool)
        or not isinstance(min_numeric_ratio, numbers.Real)
        or not math.isfinite(min_numeric_ratio)
        or not 0 <= min_numeric_ratio <= 1
    ):
        raise ValueError("min_numeric_ratio must be between 0 and 1")

    if exclude_columns is None:
        exclude_columns = []

    elif not isinstance(exclude_columns, (list, tuple)):
        raise TypeError("exclude_columns must be a list, tuple, or None")

    if any(column not in df.columns for column in exclude_columns):
        missing_columns = [
            column for column in exclude_columns
            if column not in df.columns
        ]
        raise ValueError(
            f"Excluded columns not found in dataset: {missing_columns}"
        )

    # --------------------------------------------------
    # 2. Convert columns to numeric where possible
    # --------------------------------------------------

    numeric_df = df.apply(
        lambda column: pd.to_numeric(column, errors="coerce")
    )

    # Treat positive and negative infinity as invalid values.
    numeric_df = numeric_df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # --------------------------------------------------
    # 3. Select suitable numerical features
    # --------------------------------------------------

    valid_columns = []

    for column in numeric_df.columns:

        if column in exclude_columns:
            continue

        numeric_ratio = numeric_df[column].notna().mean()

        if numeric_ratio >= min_numeric_ratio:
            valid_columns.append(column)

    if not valid_columns:
        raise ValueError("No suitable numerical columns found")

    X = numeric_df[valid_columns].copy()

    # --------------------------------------------------
    # 4. Remove constant columns
    # --------------------------------------------------

    X = X.loc[:, X.nunique(dropna=True) > 1]

    if X.empty:
        raise ValueError("No useful numerical features found")

    # --------------------------------------------------
    # 5. Track missing values and impute using medians
    # --------------------------------------------------

    imputation_summary = {}

    for column in X.columns:

        missing_count = int(X[column].isna().sum())

        if missing_count > 0:
            imputation_summary[column] = missing_count

        median_value = X[column].median()

        if pd.isna(median_value):
            raise ValueError(
                f"Unable to calculate median for column: {column}"
            )

        X[column] = X[column].fillna(median_value)

    # --------------------------------------------------
    # 6. Train Isolation Forest
    # --------------------------------------------------

    model = IsolationForest(
        contamination=float(contamination),
        random_state=random_state
    )

    predictions = model.fit_predict(X)

    # Higher score = more anomalous
    anomaly_scores = -model.decision_function(X)

    # --------------------------------------------------
    # 7. Extract anomalous records
    # --------------------------------------------------

    anomaly_positions = np.flatnonzero(predictions == -1)

    anomalies = []

    for position in anomaly_positions:

        original_row = df.iloc[position]

        anomalies.append({
            "row_position": int(position),
            "row_index": original_row.name,
            "anomaly_score": float(anomaly_scores[position]),
            "values": original_row.to_dict()
        })

    # --------------------------------------------------
    # 8. Prepare structured output
    # --------------------------------------------------

    anomaly_count = len(anomalies)

    results = {
        "features_used": X.columns.tolist(),
        "total_records": int(len(df)),
        "anomaly_count": int(anomaly_count),
        "anomaly_rate": float(anomaly_count / len(df)),
        "contamination": float(contamination),
        "imputation_summary": imputation_summary,
        "anomalies": anomalies,
        "warning": (
            "Small dataset: results are exploratory and should not "
            "be treated as definitive conclusions."
            if len(df) < 100 else None
        )
    }

    return results
