
import pandas as pd


def validate_schema(df, expected_schema):

    results = {
        "missing_columns": [],
        "unexpected_columns": [],
        "type_mismatches": [],
        "is_valid":True
    }

    actual_columns = set(df.columns)
    expected_columns = set(expected_schema.keys())

    # Check missing columns
    results["missing_columns"] = list(
        expected_columns - actual_columns            # This gives you the names of the missing columns
    )

    # Check unexpected columns
    results["unexpected_columns"] = list(
        actual_columns - expected_columns
    )

    # Check data types
    for column, expected_type in expected_schema.items():

        if column not in df.columns:  # Why skip it? Because missing columns have already been identified earlier in missing_columns
            continue

        series = df[column].dropna()

        #  df[column] → Selects one column from the DataFrame as a Pandas Series.
        #   .dropna() → Removes rows where that column contains missing values.

        # age = [21, 25, None, 30, None, 35]
        # After .dropna() :- series = [21, 25, 30, 35]


        if expected_type == "integer":
            valid = (
                pd.api.types.is_numeric_dtype(series)        # api → Pandas API namespace.   It provides access to utility functions, including data-type checks.
                and (series % 1 == 0).all()            # This checks whether every numeric value is a whole number.
            )

        elif expected_type == "float":
            valid = pd.api.types.is_numeric_dtype(series)

        elif expected_type == "string":
            valid = (
                pd.api.types.is_string_dtype(df[column])
                or df[column].dtype == "object"                  # important thing look it on the notes   
                                                                 # object describes how Pandas stores the column
            )

        else:
            raise ValueError(
                f"Unsupported expected type: {expected_type}"
            )

        if not valid:
            results["type_mismatches"].append({
                "column": column,
                "expected": expected_type,
                "actual": str(df[column].dtype)
            })

    if (results["missing_columns"] or results["unexpected_columns"] or results["type_mismatches"]):
        results["is_valid"] = False
    else:
        results["is_valid"] = True

    return results


