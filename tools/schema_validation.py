import math
import numbers

import pandas as pd


SUPPORTED_TYPES = {"integer", "float", "string", "boolean", "datetime"}


def validate_schema(df, expected_schema):
    """Validate a DataFrame without modifying it.

    Datetime values are parsed with ``pd.to_datetime``. If ``format`` is omitted,
    pandas format inference is used; when ``format`` is supplied, parsing is strict
    about that format and values that do not match are reported as invalid.
    For numeric schemas, actual null/NaN values are handled by the nullable setting.
    String "NaN", positive/negative infinity, and other non-finite values are invalid,
    not converted numeric values.
    """
    if not isinstance(expected_schema, dict):
        raise ValueError("Expected schema must be a dictionary")
    if df.columns.duplicated().any():
        duplicates = sorted(str(name) for name in df.columns[df.columns.duplicated()].tolist())
        raise ValueError(f"Duplicate DataFrame column names are not supported: {duplicates}")

    results = {
        "missing_columns": [],
        "unexpected_columns": [],
        "type_mismatches": [],
        "is_valid": True,
    }

    actual_columns = set(df.columns)
    expected_columns = set(expected_schema.keys())
    results["missing_columns"] = sorted(expected_columns - actual_columns)
    results["unexpected_columns"] = sorted(actual_columns - expected_columns)

    for column, specification in expected_schema.items():
        if column not in df.columns:
            continue
        if isinstance(specification, str):
            expected_type = specification.lower()
            nullable = True
            datetime_format = None
        elif isinstance(specification, dict):
            expected_type = str(specification.get("type", "")).lower()
            nullable = specification.get("nullable", True)
            datetime_format = specification.get("format")
        else:
            raise ValueError(f"Invalid schema specification for column '{column}'")

        if not isinstance(nullable, bool):
            raise ValueError(f"Nullable setting for '{column}' must be boolean")
        if expected_type not in SUPPORTED_TYPES:
            raise ValueError(f"Unsupported expected type: {expected_type}")
        if datetime_format is not None and (
            expected_type != "datetime" or not isinstance(datetime_format, str)
        ):
            raise ValueError(f"Datetime format for '{column}' must be a string")

        mismatch = _validate_column(
            df[column], column, expected_type, nullable, datetime_format
        )
        if mismatch:
            results["type_mismatches"].append(mismatch)

    results["is_valid"] = not (
        results["missing_columns"]
        or results["unexpected_columns"]
        or results["type_mismatches"]
    )
    return results


def _validate_column(series, column, expected_type, nullable, datetime_format=None):
    non_null = series.dropna()
    null_count = int(series.isna().sum())
    null_positions = [position for position, is_null in enumerate(series.isna().tolist()) if is_null]
    null_indexes = [_json_index(series.index[position]) for position in null_positions]
    null_violation_count = null_count if not nullable else 0

    if len(non_null) == 0:
        if not nullable:
            return _mismatch(
                column, expected_type, str(series.dtype), null_count,
                0, 0, [], [],
                f"Column '{column}' is entirely null and is not nullable",
                null_violation_count=null_violation_count,
                null_row_indexes=null_indexes,
            )
        return None

    already_correct = [False] * len(non_null)
    convertible = [False] * len(non_null)

    if expected_type == "integer":
        for position, value in enumerate(non_null.tolist()):
            if isinstance(value, bool):
                continue
            if isinstance(value, numbers.Integral):
                already_correct[position] = True
            elif isinstance(value, numbers.Real):
                try:
                    numeric_value = float(value)
                    if math.isfinite(numeric_value) and numeric_value.is_integer():
                        already_correct[position] = True
                except (TypeError, ValueError, OverflowError):
                    pass
            elif isinstance(value, str):
                try:
                    int(value.strip())
                    convertible[position] = True
                    continue
                except (TypeError, ValueError, OverflowError):
                    pass
                try:
                    converted = float(value)
                    if math.isfinite(converted) and converted.is_integer():
                        convertible[position] = True
                except (TypeError, ValueError, OverflowError):
                    pass
    elif expected_type == "float":
        for position, value in enumerate(non_null.tolist()):
            if isinstance(value, bool):
                continue
            if isinstance(value, numbers.Real):
                try:
                    if math.isfinite(float(value)):
                        already_correct[position] = True
                except (TypeError, ValueError, OverflowError):
                    pass
            elif isinstance(value, str):
                try:
                    converted = float(value)
                    if math.isfinite(converted):
                        convertible[position] = True
                except (TypeError, ValueError, OverflowError):
                    pass
    elif expected_type == "string":
        already_correct = [isinstance(value, str) for value in non_null.tolist()]
    elif expected_type == "boolean":
        truthy = {"true", "false", "1", "0", "yes", "no", "t", "f"}
        for position, value in enumerate(non_null.tolist()):
            if isinstance(value, bool):
                already_correct[position] = True
            elif isinstance(value, str) and value.strip().lower() in truthy:
                convertible[position] = True
            elif isinstance(value, numbers.Real) and not isinstance(value, bool) and value in (0, 1):
                convertible[position] = True
    elif expected_type == "datetime":
        if pd.api.types.is_datetime64_any_dtype(series.dtype):
            already_correct = [True] * len(non_null)
        else:
            try:
                parsed = pd.to_datetime(
                    non_null,
                    errors="coerce",
                    format=datetime_format,
                )
                convertible = [bool(pd.notna(value)) for value in parsed.tolist()]
            except (TypeError, ValueError):
                convertible = [False] * len(non_null)
            except OverflowError:
                convertible = [False] * len(non_null)

    invalid_positions = [
        position for position, (correct, can_convert) in enumerate(zip(already_correct, convertible))
        if not correct and not can_convert
    ]
    invalid = non_null.iloc[invalid_positions]
    already_count = int(sum(already_correct))
    convertible_count = int(sum(convertible))
    invalid_count = int(len(invalid))

    if invalid_count == 0:
        if not nullable and null_count:
            return _mismatch(
                column, expected_type, str(series.dtype), null_count,
                already_count, 0, [], [],
                f"Column '{column}' contains {null_count} null value(s) but is not nullable",
                convertible_count=convertible_count,
                null_violation_count=null_violation_count,
                null_row_indexes=null_indexes,
            )
        return None

    invalid_values = [_json_value(value) for value in invalid.tolist()[:20]]
    invalid_indexes = [_json_index(index) for index in invalid.index.tolist()]
    message = (
        f"Column '{column}' has {invalid_count} invalid value(s), "
        f"{already_count} already correct, and {convertible_count} convertible for {expected_type}"
    )
    if null_violation_count:
        message += f"; {null_violation_count} null value(s) violate non-nullable policy"
    return _mismatch(
        column, expected_type, str(series.dtype), null_count,
        already_count, invalid_count, invalid_indexes, invalid_values, message,
        convertible_count=convertible_count,
        null_violation_count=null_violation_count,
        null_row_indexes=null_indexes,
    )


def _mismatch(column, expected, actual, null_count, already_count, invalid_count,
              invalid_indexes, invalid_values, message, convertible_count=0,
              null_violation_count=0, null_row_indexes=None):
    affected_row_count = invalid_count + null_violation_count
    return {
        "column": column,
        "expected": expected,
        "actual": actual,
        "null_count": null_count,
        "null_violation_count": null_violation_count,
        "null_row_indexes": null_row_indexes or [],
        "affected_row_count": affected_row_count,
        "already_correct_count": already_count,
        "convertible_count": convertible_count,
        "invalid_count": invalid_count,
        "invalid_values": invalid_values,
        "invalid_row_indexes": invalid_indexes,
        "message": message,
    }


def _json_value(value):
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, (str, bool, int)):
        return value
    return str(value)


def _json_index(value):
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        return value
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except (TypeError, ValueError, OverflowError):
            pass
    if isinstance(value, (list, tuple)):
        return [_json_index(item) for item in value]
    return str(value)
