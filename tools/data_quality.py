
import math
import numbers

import pandas as pd


def missing_value_counts(df):
    return {str(column): int(count) for column, count in df.isna().sum().items()}


def duplicate_record_count(df):
    return int(df.duplicated().sum())


def empty_column_names(df):
    return [str(column) for column in df.columns if df[column].isna().all() or len(df[column]) == 0]


def constant_column_names(df):
    names = []
    for column in df.columns:
        series = df[column]
        if len(series) > 0 and not series.isna().all() and series.nunique(dropna=True) == 1:
            names.append(str(column))
    return names


def column_quality_statistics(df):
    statistics = {}
    for column in df.columns:
        series = df[column]
        count = int(series.count())
        missing = int(series.isna().sum())
        item = {
            "dtype": str(series.dtype),
            "count": count,
            "missing_count": missing,
            "missing_percentage": float(round(missing / len(df) * 100, 6)) if len(df) else 0.0,
            "unique_count": int(series.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(series):
            numeric = pd.to_numeric(series, errors="coerce").dropna()
            numeric = numeric.map(
                lambda value: value if pd.notna(value) and math.isfinite(float(value)) else None
            ).dropna()
            if len(numeric):
                item.update({
                    "min": _json_number(numeric.min()),
                    "max": _json_number(numeric.max()),
                    "mean": _json_number(numeric.mean()),
                })
        statistics[str(column)] = item
    return statistics


def non_numeric_values(df, numeric_columns=None):
    if numeric_columns is None:
        numeric_columns = [
            str(column) for column in df.columns
            if pd.api.types.is_numeric_dtype(df[column])
        ]

    results = {}
    if isinstance(numeric_columns, str):
        numeric_columns = [numeric_columns]
    for column in numeric_columns:
        if column not in df.columns:
            continue
        if getattr(df[column], "ndim", 1) != 1:
            continue
        invalid_positions = []
        for position, value in enumerate(df[column].tolist()):
            if pd.isna(value):
                continue
            numeric_value = _to_finite_numeric(value)
            if numeric_value is None:
                invalid_positions.append(position)
        count = len(invalid_positions)
        if count:
            results[column] = {
                "count": count,
                "row_indexes": [_json_index(df.index[position]) for position in invalid_positions],
                "values": _sample_values(df[column].iloc[invalid_positions]),
            }
    return results


def validate_business_rules(df, rules=None):
    """Validate configured business rules.

    Unique rules count every row in a duplicated group and ignore null values.
    Numeric rules treat actual null/NaN values as missing and do not count them
    as numeric violations. Explicit string "NaN", infinities, and non-finite
    numeric values are invalid. Positive and negative infinity are never valid
    finite numeric values.
    """
    violations = []
    missing_columns = []
    unique_semantics = {}
    if rules is None:
        rules = {}
    if not isinstance(rules, dict):
        raise ValueError("Business-rule configuration must be a dictionary")

    for column, rule in (rules or {}).items():
        if not isinstance(column, str) or not column:
            raise ValueError("Business-rule column names must be non-empty strings")
        if not isinstance(rule, dict):
            raise ValueError(f"Business rule for '{column}' must be a dictionary")

        rule_type = rule.get("type")
        supported = {"numeric_range", "non_negative", "unique", "allowed_values", "categorical", "not_null", "non_null", "nullable"}
        if rule_type not in supported:
            raise ValueError(f"Unsupported business rule type for '{column}': {rule_type}")

        if rule_type == "numeric_range":
            minimum = rule.get("min")
            maximum = rule.get("max")
            for name, value in (("min", minimum), ("max", maximum)):
                if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
                    raise ValueError(f"Business-rule '{name}' for '{column}' must be numeric")
                if isinstance(value, float) and not math.isfinite(value):
                    raise ValueError(f"Business-rule '{name}' for '{column}' must be finite")
            if minimum is not None and maximum is not None and minimum > maximum:
                raise ValueError(f"Business-rule range for '{column}' has min greater than max")

        if rule_type in ("allowed_values", "categorical"):
            allowed = rule.get("allowed", rule.get("values"))
            if allowed is None or not isinstance(allowed, (list, tuple, set)):
                raise ValueError(f"Business rule for '{column}' requires a list-valued allowed/values field")

        if rule_type in ("not_null", "non_null", "nullable"):
            nullable = rule.get("nullable")
            if nullable is not None and not isinstance(nullable, bool):
                raise ValueError(f"Business-rule 'nullable' for '{column}' must be boolean")

        if column not in df.columns:
            missing_columns.append(str(column))
            continue

        series = df[column]

        if rule_type == "numeric_range":
            minimum = rule.get("min")
            maximum = rule.get("max")
            mask = pd.Series(False, index=df.index, dtype=bool)
            for position, value in enumerate(series.tolist()):
                if pd.isna(value):
                    continue
                numeric_value = _to_finite_numeric(value)
                violates = numeric_value is None
                if numeric_value is not None:
                    if minimum is not None:
                        violates = violates or numeric_value < minimum
                    if maximum is not None:
                        violates = violates or numeric_value > maximum
                mask.iloc[position] = violates
            _add_violation(violations, df, column, "numeric_range", mask, rule)
        elif rule_type == "non_negative":
            mask = pd.Series(False, index=df.index, dtype=bool)
            for position, value in enumerate(series.tolist()):
                if pd.isna(value):
                    continue
                numeric_value = _to_finite_numeric(value)
                mask.iloc[position] = numeric_value is None or numeric_value < 0
            _add_violation(violations, df, column, "non_negative", mask, rule)
        elif rule_type == "unique":
            unique_semantics[column] = "ignore_nulls_count_duplicate_group_rows"
            duplicated = series.notna() & series.duplicated(keep=False)
            _add_violation(violations, df, column, "unique", duplicated, rule)
        elif rule_type in ("allowed_values", "categorical"):
            allowed = rule.get("allowed", rule.get("values", []))
            mask = series.notna() & ~series.isin(allowed)
            _add_violation(violations, df, column, "allowed_values", mask, rule)
        elif rule_type in ("not_null", "non_null", "nullable"):
            nullable = rule.get("nullable", rule_type != "not_null" and rule_type != "non_null")
            if not nullable:
                _add_violation(violations, df, column, "not_null", series.isna(), rule)
        else:
            violations.append({
                "column": str(column),
                "rule": str(rule_type),
                "count": 0,
                "row_indexes": [],
                "values": [],
                "message": f"Unsupported business rule type: {rule_type}",
            })

    return {
        "violations": violations,
        "missing_rule_columns": missing_columns,
        "unique_semantics": unique_semantics,
        "is_valid": not violations and not missing_columns,
    }


def _add_violation(violations, df, column, rule_name, mask, rule):
    count = int(mask.sum())
    if count:
        positions = [position for position, violated in enumerate(mask.tolist()) if violated]
        violations.append({
            "column": str(column),
            "rule": rule_name,
            "count": count,
            "row_indexes": [_json_index(df.index[position]) for position in positions],
            "row_positions": positions,
            "values": _sample_values(df[column].iloc[positions]),
            "message": rule.get("message") or f"{column} violated {rule_name} constraint",
        })


def _sample_values(series, limit=20):
    values = []
    for value in series.tolist()[:limit]:
        if value is None:
            values.append(None)
        elif pd.isna(value):
            values.append(None)
        elif isinstance(value, (bool, int, float)):
            values.append(_json_number(value))
        else:
            values.append(str(value))
    return values


def _json_number(value):
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
    return value.item() if hasattr(value, "item") else value


def _to_finite_numeric(value):
    if pd.isna(value):
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        try:
            converted = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return converted if math.isfinite(converted) else None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        lower = text.lower()
        if lower in {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}:
            return None
        try:
            return int(text)
        except (TypeError, ValueError, OverflowError):
            try:
                converted = float(text)
            except (TypeError, ValueError, OverflowError):
                return None
            return converted if math.isfinite(converted) else None
    return None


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


def analyze_data_quality(df, rules=None, numeric_columns=None):
    if df.columns.duplicated().any():
        duplicates = sorted(str(name) for name in df.columns[df.columns.duplicated()].tolist())
        raise ValueError(f"Duplicate DataFrame column names are not supported: {duplicates}")

    missing = missing_value_counts(df)
    business_rules = validate_business_rules(df, rules)
    if numeric_columns is None:
        numeric_columns = [
            str(column) for column in df.columns
            if pd.api.types.is_numeric_dtype(df[column])
        ]
    numeric_columns = list(dict.fromkeys(numeric_columns))
    for column, rule in (rules or {}).items():
        if rule and rule.get("type") in ("numeric_range", "non_negative") and column not in numeric_columns:
            numeric_columns.append(column)
    non_numeric = non_numeric_values(df, numeric_columns)
    duplicate_records = duplicate_record_count(df)
    duplicate_transaction_ids = (
        int(df["transaction_id"].duplicated().sum())
        if "transaction_id" in df.columns
        else 0
    )
    empty_columns = empty_column_names(df)
    constant_columns = constant_column_names(df)

    results = {
        "missing_values": missing,
        "duplicate_records": duplicate_records,
        "duplicate_transaction_ids": duplicate_transaction_ids,
        "empty_columns": empty_columns,
        "constant_columns": constant_columns,
        "column_statistics": column_quality_statistics(df),
        "non_numeric_values": non_numeric,
        "invalid_values": {},
        "range_violations": {},
        "business_rules": business_rules,
        "is_valid": not (
            non_numeric
            or business_rules["violations"]
            or business_rules["missing_rule_columns"]
        ),
    }
    return results
