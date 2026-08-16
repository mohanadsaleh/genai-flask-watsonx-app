import pandas as pd
from agents import load_dataset, query_dataframe, create_df_agent


def test_load_dataset():
    """Dataset should load properly into a DataFrame with expected columns."""
    df = load_dataset()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 10
    assert "order_id" in df.columns
    assert "customer_name" in df.columns
    assert "product" in df.columns
    assert "price" in df.columns


def test_query_dataframe_rows():
    """query_dataframe should return row count information."""
    result = query_dataframe("How many rows are in the data frame?")
    assert "10" in result or "rows" in result.lower()
