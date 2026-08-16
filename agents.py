import os
import pandas as pd
from typing import Any, Optional
from model import get_chat_model
from config import config

# Path to default dataset
DEFAULT_DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "data.csv")


def load_dataset(csv_path: str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Loads CSV file into a pandas DataFrame."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset file not found at: {csv_path}")
    return pd.read_csv(csv_path)


def create_df_agent(
    df: Optional[pd.DataFrame] = None,
    csv_path: str = DEFAULT_DATA_PATH,
    model_name: Optional[str] = None,
    allow_dangerous_code: bool = True
):
    """
    Creates a LangChain Pandas DataFrame Agent matching Step 17 in curriculum.
    
    SECURITY NOTE:
    The `allow_dangerous_code=True` flag permits Python code execution on the server.
    This agent should be isolated from public untrusted API endpoints.
    """
    if df is None:
        df = load_dataset(csv_path)

    llm = get_chat_model(model_name)

    # In mock mode, return a wrapper that answers standard data queries safely
    if config.IS_MOCK:
        class MockPandasAgent:
            def __init__(self, dataframe):
                self.df = dataframe

            def invoke(self, input_data: Any) -> dict:
                query = input_data if isinstance(input_data, str) else input_data.get("input", "")
                lower = query.lower()
                if "how many rows" in lower or "row count" in lower or "number of rows" in lower or "rows" in lower:
                    return {"output": f"There are {len(self.df)} rows in the dataframe."}
                if "columns" in lower or "column names" in lower:
                    return {"output": f"Columns: {', '.join(self.df.columns)}"}
                return {"output": f"Analyzed dataframe with shape {self.df.shape}."}

        return MockPandasAgent(df)

    from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
    return create_pandas_dataframe_agent(
        llm=llm,
        df=df,
        verbose=False,
        allow_dangerous_code=allow_dangerous_code
    )


def query_dataframe(query: str, csv_path: str = DEFAULT_DATA_PATH, model_name: Optional[str] = None) -> str:
    """Executes a natural language query against the dataset."""
    agent = create_df_agent(csv_path=csv_path, model_name=model_name)
    result = agent.invoke(query)
    if isinstance(result, dict):
        return result.get("output", str(result))
    return str(result)
