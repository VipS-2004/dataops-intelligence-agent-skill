import pandas as pd

from evidently import Report
from evidently.metrics import ValueDrift
from scipy.stats import ks_2samp

def calculate_psi(reference, current, column):

    # reference: historical or baseline values
    # current: new dataset values
    # column: name of the feature being analyzed, such as "income" or "age"

    reference_df = pd.DataFrame({column: reference})

    current_df = pd.DataFrame({column: current})

    # column = "income"
    # reference = [20000, 25000, 30000, 35000]

    # {
    # "income": [20000, 25000, 30000, 35000]
    #  }

    # the resulting DataFrame:

    # | Index  | income |
    # |--------|--------|
    # | 0      | 20000  |
    # | 1      | 25000  |
    # | 2      | 30000  |
    # | 3      | 35000  |


    report = Report([
        ValueDrift(
            column=column,
            method="psi"
        )
    ])

    #  Report is a class provided by Evidently
    #  It creates a report that can contain one or more metrics

    # The list [...] contains the metrics we want Evidently to calculate

    # In our code, we're adding only one metric

    # ValueDrift is an Evidently metric used to measure distribution drift in a particular feature.
    # column=column: Specifies which column to analyze
    # method="psi": Specifies that we want to use Population Stability Index to measure drift

    # Report() = creates the report NOT THE CALCULATION HAPPENED HERE

     
    # The CALCULATION HAPPENS HERE  :-  
    
    # we execute the Evidently report, extract the PSI score, and return it.


    snapshot = report.run(current_data=current_df,reference_data=reference_df)

    

    result = snapshot.dict()

    psi = result["metrics"][0]["value"]

    # result["metrics"] accesses the metrics list
    # [0] selects its first metric
    #  ["value"] retrieves the calculated metric value

    return float(psi)

def calculate_ecdf_distance(reference, current):

    result = ks_2samp(reference,current)

    return float(result.statistic)  # result.statistic :- Maximum ECDF distance

def detect_drift(
    baseline_df,
    current_df,
    psi_threshold=0.2,
    ecdf_threshold=0.1
):

    results = {
        "columns": {},  # Stores the calculated PSI and ECDF scores and their detection flags for each analyzed column.
        "drifted_columns": [],  # Stores names of columns where drift was detected.
        "skipped_columns": {}   #  Stores columns that couldn't be analyzed and the reason they were skipped.
    }

    # Example : -


#     results = {
#     "columns": {
#         "income": {
#             "psi": 2.89,
#             "ecdf_distance": 0.32,
#             "psi_detected": True,
#             "ecdf_detected": True,
#             "drift_detected": True
#         }
#     },
#     "drifted_columns": ["income"],
#     "skipped_columns": {
#         "region": "Not sufficiently numeric"
#     }
# }

    common_columns = sorted(   # Find common columns that present in both
        set(baseline_df.columns)
        & set(current_df.columns)
    )

    for column in common_columns:

        baseline_values = pd.to_numeric(
            baseline_df[column],
            errors="coerce"
        )

        current_values = pd.to_numeric(
            current_df[column],
            errors="coerce"
        )

        # Calculate how much of each column is numeric

        # notna() :- Checks whether each value is NOT missing.

        # baseline_values = [20000, 30000, NaN, 40000, NaN]
        #                   [True, True, False, True, False]

        # True: Valid, non-missing value. 
        # False: Missing value (NaN)

        baseline_ratio = baseline_values.notna().mean()

        current_ratio = current_values.notna().mean()

        if baseline_ratio < 0.8 or current_ratio < 0.8:
            results["skipped_columns"][column] = (
                "Not sufficiently numeric"
            )
            continue

        # These two lines remove missing values (NaN) and 
        # convert the remaining Pandas Series into NumPy arrays

        baseline_values = baseline_values.dropna().to_numpy()
        current_values = current_values.dropna().to_numpy()

        if len(baseline_values) < 8 or len(current_values) < 8:
            results["skipped_columns"][column] = (
                "Insufficient observations"
            )
            continue

        # Calculate PSI using Evidently
        psi = calculate_psi(baseline_values,current_values,column)

        # Calculate ECDF distance using SciPy
        ecdf_distance = calculate_ecdf_distance(baseline_values,current_values)

        psi_detected = psi >= psi_threshold

        ecdf_detected = (ecdf_distance >= ecdf_threshold)

        drift_detected = (psi_detected or ecdf_detected)

        results["columns"][column] = {
            "psi": psi,
            "ecdf_distance": ecdf_distance,
            "psi_detected": bool(psi_detected),
            "ecdf_detected": bool(ecdf_detected),
            "drift_detected": bool(drift_detected)
        }

        if drift_detected:
            results["drifted_columns"].append(column)

    return results


# Think of both as tools that check whether your new data behaves differently from your historical data.

# 1. PSI (Population Stability Index)
# PSI mainly tells you how much the distribution of data has changed across different groups (bins).

# Example:

# Historically, customer incomes were:

# - Low income: 60%
# - Medium income: 30%
# - High income: 10%

# Now:

# - Low income: 10%
# - Medium income: 30%
# - High income: 60%

# PSI detects that the distribution has shifted significantly.

# 2. ECDF Distance
# ECDF mainly tells you how different the overall distribution of two datasets is, by comparing their cumulative values.

# Example:

# Historical customer ages:

# [20, 25, 30, 35, 40]

# Current customer ages:

# [40, 45, 50, 55, 60]

# ECDF detects that the current age distribution has shifted towards older customers.

# The main difference
# - PSI: How much have the proportions across different groups changed?
# - ECDF: How different are the overall distributions of the two datasets?