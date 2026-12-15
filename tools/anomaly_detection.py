
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

# Anomaly Detection is the process of identifying unusual data points that behave differently from the majority of the dataset.

# Anomaly Detection finds records that look unusual compared with the rest of dataset.


def detect_anomalies(df,contamination=0.1,random_state=42):

    # df : - dataset on which we want to detect anomalies
    # contamination = 0.1 :- Expected proportion of anomalies , set to 10% by default

    if df.empty or len(df) < 8:
        raise ValueError("Dataset must contain at least 8 records")

    if not 0 < contamination <= 0.5:
        raise ValueError("Contamination must be between 0 and 0.5")

    # Convert columns to numeric where possible
    numeric_df = df.apply(lambda column: pd.to_numeric(column, errors="coerce"))

    # Select columns with at least 80% numeric values
    valid_columns = [
        column
        for column in numeric_df.columns
        if numeric_df[column].notna().mean() >= 0.8]

    if not valid_columns:
        raise ValueError("No suitable numerical columns found")

    X = numeric_df[valid_columns].copy()

    # Fill missing values using column medians
    X = X.fillna(X.median())

    # Remove constant columns     # A Constant column is a column where every row contains the same value

    # | age |income|code|
    # |----|-------|----|
    # | 20 | 30000 | 91 |
    # | 25 | 40000 | 91 |
    # | 30 | 50000 | 91 |
    # | 35 | 60000 | 91 |

    # X.nunique() counts the number of unique values in each column
    # > 1 checks whether a column has more than one unique value
    # X.loc[:, ...] selects columns based on that condition.
    # : means keep all rows


    X = X.loc[:, X.nunique() > 1]

    if X.empty:
        raise ValueError(
            "No useful numerical features found"
        )

    # Create and train Isolation Forest
    model = IsolationForest(
        contamination=contamination,
        random_state=random_state
    )

    predictions = model.fit_predict(X)

   # - fit() learns patterns from the numerical dataset X.
   # - predict() identifies which records are normal and which are anomalous.
   # fit_predict() combines both operations into one call

#    Prediction	Meaning
#       1	       Normal observation
#      -1	       Anomalous observation


#     Example:
#             predictions = [1, 1, -1, 1, -1, 1]


#     This means:
#           - Records 1, 2, 4 and 6 are considered normal.
#           - Records 3 and 5 are considered anomalies.

    # Higher score means more anomalous
    # This line calculates how unusual each record is according to the model
    anomaly_scores = -model.decision_function(X)  # Returns a score for every record

    # Important: Isolation Forest's original decision scores work in the opposite direction:

    # - Higher decision score = more normal.
   # - Lower decision score = more anomalous.

    # That's why your code uses the negative sign:
    # -model.decision_function(X)


   # It reverses the direction so that:

    # - Higher anomaly score = more anomalous.
    # - Lower anomaly score = more normal.

    # Example:

      # Record	Original decision score  	Anomaly score after negation
      # A	               0.15	                  -0.15
      # B	               0.10	                  -0.10
      # C	              -0.08                    0.08
      # D	               0.12	                   -0.12


     # Record C has the highest anomaly score, so it is the most unusual among these records.




    # Extract suspicious records
    anomaly_indices = np.where(predictions == -1)[0]  # [0] extracts the array of indices from NumPy's result

    anomalies = []

    for index in anomaly_indices:

        anomalies.append({
            "row_index": df.index[index],
            "anomaly_score": float(
                anomaly_scores[index]
            ),
            "values": X.iloc[index].to_dict()  # This stores  original/ the actual feature values of the anomalous record
        })

        # X.iloc[index] selects a row by its numerical position.
        # .to_dict() converts that row into a dictionary

    results = {
        "features_used": X.columns.tolist(),
        "total_records": len(df),
        "anomaly_count": len(anomalies),
        "anomaly_rate": len(anomalies) / len(df),
        "anomalies": anomalies,
        "warning": (
            "Small dataset: results are exploratory"
            if len(df) < 100 else None                   # the dataset contains fewer than 100 records, so the anomaly detection results should be treated as exploratory,
                                                         # not highly reliable conclusions
        )
    }

    return results
