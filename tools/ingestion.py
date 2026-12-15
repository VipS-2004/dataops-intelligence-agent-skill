
import pandas as pd
from pathlib import Path


# ingestion.py loads the dataset into a Pandas DataFrame, which represents data in rows and columns

# It also extracts metadata such as:

# - Column names
# - Data types
# - Missing-value counts

def load_dataset(file_path: str):
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)

    elif path.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(path)

    else:
        raise ValueError("Unsupported file format")

    if df.empty:
        raise ValueError("Dataset is empty")

    metadata = {
        "file_name": path.name,
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": df.columns.tolist(),
        "data_types": df.dtypes.astype(str).to_dict(),   # This tells you the data type of every column in the DataFrame.
        "missing_values": df.isnull().sum().to_dict()  # column-wise
    }

      

    return df, metadata

    # to_dict()

    #  {
    #     "age": 2,
    #     "income": 1,
    #     "purchase_amount": 1
    #  }
