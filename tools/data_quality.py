
import pandas as pd


def analyze_data_quality(df):

    results = {
        "missing_values": {},
        "duplicate_records": 0,
        "duplicate_transaction_ids": 0,
        "invalid_values": {},                  # This section checks whether the dataset contains negative purchase amounts.
        "range_violations": {}
    }

    # 1. Missing value detection
    missing = df.isnull().sum()                 #This line counts how many missing values (NaN or None) exist in each column.

    results["missing_values"] = {}

    for column, count in missing.items():      #  its the same above missing . missing is a Pandas Series that behaves like a mapping of column names to counts
      if count > 0:
        results["missing_values"][column] = int(count)         # column becomes the key.
                                                               # int(count) becomes the value.

    # 2. Duplicate record detection
    results["duplicate_records"] = int(
        df.duplicated().sum()               # This counts duplicate rows across the entire DataFrame
    )
    # Example:

    #                 age	income
    
    #                 21	30000
    #                 25	40000
    #                 21	30000
    #                 30	50000

    # df.duplicated().sum() returns 1

    # 3. Duplicate transaction ID detection
    if "transaction_id" in df.columns:
        results["duplicate_transaction_ids"] = int(
            df["transaction_id"].duplicated().sum()
        )

    # 4. Invalid purchase amounts
    if "purchase_amount" in df.columns:
        invalid_amounts = pd.to_numeric(                      #  It tries to convert the column values into numeric values.
            df["purchase_amount"], errors="coerce"            #   errors="coerce" :-  If Pandas cannot convert a value into a number, it replaces that value with NaN instead of throwing an error.
        )                                                     #   "1000"	1000
                                                              #   "hello"	NaN

        results["invalid_values"]["negative_purchase_amounts"] = int(
            (invalid_amounts < 0).sum()
        )

    #  One important code-review observation

    # current code detects negative values, but it does not count values converted to NaN because they were non-numeric.

    # For example, "hello" becomes NaN, but it isn't counted as a negative amount.
    # Also, NaN values are not counted as negative because comparisons with NaN return False.      
                                                        

    # 5. Age range validation
    if "age" in df.columns:
        ages = pd.to_numeric(
            df["age"], errors="coerce"
        )

        results["range_violations"]["invalid_ages"] = int(
            ((ages < 0) | (ages > 120)).sum()
        )

    return results
