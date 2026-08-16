import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Config:
    """Application configuration and credentials management."""

    # IBM watsonx.ai Credentials
    IBM_WATSONX_API_KEY: str = os.getenv("IBM_WATSONX_API_KEY", "").strip()
    IBM_WATSONX_URL: str = os.getenv("IBM_WATSONX_URL", "https://us-south.ml.cloud.ibm.com").strip()
    IBM_WATSONX_PROJECT_ID: str = os.getenv("IBM_WATSONX_PROJECT_ID", "skills-network").strip()

    # Model Settings
    DEFAULT_MODEL_ID: str = os.getenv("DEFAULT_MODEL_ID", "ibm/granite-4-h-small").strip()
    MAX_NEW_TOKENS: int = int(os.getenv("MAX_NEW_TOKENS", "250"))
    TEMPERATURE: float = float(os.getenv("TEMPERATURE", "0.5"))

    # Server Settings
    PORT: int = int(os.getenv("PORT", "5000"))
    DEBUG: bool = os.getenv("FLASK_DEBUG", "True").lower() in ("true", "1", "yes")

    # Execution Mode: If MOCK_LLM is 'true' or if no API key is provided, use mock engine
    _mock_env = os.getenv("MOCK_LLM", "auto").lower()
    IS_MOCK: bool = (_mock_env == "true") or (_mock_env == "auto" and not IBM_WATSONX_API_KEY)

    @classmethod
    def get_credentials(cls) -> dict:
        """Returns credentials dictionary for IBM watsonx SDK."""
        return {
            "url": cls.IBM_WATSONX_URL,
            "apikey": cls.IBM_WATSONX_API_KEY
        }


config = Config()
