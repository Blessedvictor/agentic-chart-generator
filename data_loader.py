from pathlib import Path
import pandas as pd


def load_and_prepare_data(dataset_path: str) -> pd.DataFrame:
    # Convert the file location into a Path object
    path = Path(dataset_path)

    # Check whether the dataset exists
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path.resolve()}"
        )

    # Load the CSV into a Pandas DataFrame
    df = pd.read_csv(path)

    # Columns our application expects
    required_columns = {
        "date",
        "time",
        "cash_type",
        "card",
        "price",
        "coffee_name"
    }

    # Check whether required columns are available
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    # Convert date strings into datetime objects and extract year, month, quarter
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter

    return df
