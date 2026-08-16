import json
import logging
from typing import Any, List, Optional
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import SimpleChatModel
from langchain_core.messages import BaseMessage, AIMessage
from config import config

logger = logging.getLogger(__name__)

# Model ID mapping shorthand
MODEL_REGISTRY = {
    "granite": "ibm/granite-4-h-small",
    "mixtral": "ibm-mistralai/mixtral-8x7b-instruct-v01",
    "ibm/granite-4-h-small": "ibm/granite-4-h-small",
    "ibm-mistralai/mixtral-8x7b-instruct-v01": "ibm-mistralai/mixtral-8x7b-instruct-v01"
}


def resolve_model_id(model_name: Optional[str]) -> str:
    """Resolves model aliases to exact watsonx foundation model IDs."""
    if not model_name:
        return config.DEFAULT_MODEL_ID
    normalized = model_name.strip().lower()
    return MODEL_REGISTRY.get(normalized, model_name.strip())


class MockWatsonxChatModel(SimpleChatModel):
    """
    Deterministic Mock Chat Model for offline testing and educational demonstrations.
    Simulates IBM watsonx.ai foundation model outputs accurately across tasks.
    """
    model_id: str = "mock-watsonx"
    temperature: float = 0.5
    max_new_tokens: int = 250

    @property
    def _llm_type(self) -> str:
        return "mock-watsonx-chat-model"

    def _call(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        # Extract the prompt text from messages
        full_text = " ".join([m.content for m in messages if isinstance(m.content, str)])
        return self._generate_response(full_text)

    def _generate_response(self, text: str) -> str:
        lower = text.lower()

        # 1. Capital of Canada direct question
        if "capital of canada" in lower:
            return "Ottawa"

        # 2. Few-shot past tense
        if "input: sing" in lower:
            return "sang"
        if "input: swim" in lower:
            return "swam"
        if "past tense" in lower and "input:" in lower:
            word = text.split("Input:")[-1].split("Output:")[0].strip()
            return f"{word}ed"

        # 3. Structured JSON customer support triage (prioritize if JSON schema or triage prompt)
        if "ai customer support triage" in lower or "json" in lower or "sentiment" in lower or "airesponse" in lower:
            sentiment = 25
            summary = "Customer received the wrong product."
            response = "We apologize for the inconvenience and will help resolve the issue immediately."

            if "excellent" in lower or "great" in lower or "love" in lower or "satisfied" in lower:
                sentiment = 95
                summary = "Customer is delighted with the service."
                response = "Thank you so much for your positive feedback! We are thrilled to assist you."
            elif "wrong product" in lower or "wrong" in lower or "broken" in lower or "delayed" in lower:
                sentiment = 20
                summary = "The customer reported receiving the wrong product."
                response = "We deeply apologize for the mix-up and will expedite the correct item or process a full refund right away."

            data = {
                "summary": summary,
                "sentiment": sentiment,
                "response": response
            }
            return json.dumps(data)

        # 4. Comma-separated list demo
        if "comma-separated" in lower or "programming languages" in lower or "languages" in lower:
            if "python, javascript" not in text:
                return "Python, JavaScript, C++, Java, Go"

        # 5. Translation
        if "translate" in lower:
            if "hello, how are you?" in lower or "hello" in lower:
                return "مرحباً، كيف حالك؟"
            return "مرحباً بالعالم"

        # 6. Summary (executive summarizer)
        if "executive summarizer" in lower or "summarize" in lower:
            return "This message discusses a general product or service inquiry."

        # 7. Default fallback response
        return "This is a simulated AI response from the watsonx educational model engine."


def get_raw_watsonx_inference(model_id: Optional[str] = None, params: Optional[dict] = None):
    """
    Returns an ibm_watsonx_ai ModelInference instance when credentials are valid,
    or None if running in Mock mode.
    """
    resolved_id = resolve_model_id(model_id)
    if config.IS_MOCK:
        return None

    try:
        from ibm_watsonx_ai import Credentials
        from ibm_watsonx_ai.foundation_models import ModelInference
        from ibm_watsonx_ai.metanames import GenTextParamsMetaNames

        default_params = {
            GenTextParamsMetaNames.DECODING_METHOD: "greedy",
            GenTextParamsMetaNames.MAX_NEW_TOKENS: config.MAX_NEW_TOKENS,
            GenTextParamsMetaNames.TEMPERATURE: config.TEMPERATURE,
        }
        if params:
            default_params.update(params)

        credentials = Credentials(
            url=config.IBM_WATSONX_URL,
            api_key=config.IBM_WATSONX_API_KEY
        )

        return ModelInference(
            model_id=resolved_id,
            params=default_params,
            credentials=credentials,
            project_id=config.IBM_WATSONX_PROJECT_ID
        )
    except Exception as e:
        logger.warning(f"Could not initialize live IBM watsonx.ai ModelInference: {e}. Falling back to mock.")
        return None


def generate_raw_text(prompt: str, model_id: Optional[str] = None, params: Optional[dict] = None) -> str:
    """
    Demonstrates direct Foundation Model text generation matching Step 5 in curriculum.
    """
    inference = get_raw_watsonx_inference(model_id, params)
    if inference is not None:
        result = inference.generate(prompt)
        return result["results"][0]["generated_text"].strip()

    # Mock response
    mock_model = MockWatsonxChatModel(model_id=resolve_model_id(model_id))
    return mock_model._generate_response(prompt).strip()


class WatsonxChatWrapper(SimpleChatModel):
    """
    LangChain compatible ChatModel wrapper around ibm_watsonx_ai ModelInference.
    """
    model_id: str = "ibm/granite-4-h-small"
    temperature: float = 0.5
    max_new_tokens: int = 250
    project_id: str = "skills-network"

    @property
    def _llm_type(self) -> str:
        return "watsonx-chat-wrapper"

    def _call(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        prompt_str = "\n".join([f"{m.type}: {m.content}" for m in messages])
        try:
            from ibm_watsonx_ai import Credentials
            from ibm_watsonx_ai.foundation_models import ModelInference
            from ibm_watsonx_ai.metanames import GenTextParamsMetaNames

            credentials = Credentials(
                url=config.IBM_WATSONX_URL,
                api_key=config.IBM_WATSONX_API_KEY
            )
            params = {
                GenTextParamsMetaNames.MAX_NEW_TOKENS: self.max_new_tokens,
                GenTextParamsMetaNames.TEMPERATURE: self.temperature,
            }
            inference = ModelInference(
                model_id=self.model_id,
                params=params,
                credentials=credentials,
                project_id=self.project_id
            )
            res = inference.generate_text(prompt=prompt_str)
            return res.strip()
        except Exception as e:
            logger.warning(f"Error calling live Watsonx API: {e}. Using mock generation.")
            mock = MockWatsonxChatModel(model_id=self.model_id)
            return mock._call(messages, stop=stop, run_manager=run_manager, **kwargs)


def get_chat_model(model_id: Optional[str] = None, **kwargs) -> SimpleChatModel:
    """
    Factory function returning a LangChain Runnable ChatModel.
    Returns WatsonxChatWrapper if live credentials exist, otherwise MockWatsonxChatModel.
    """
    resolved_id = resolve_model_id(model_id)
    temp = kwargs.get("temperature", config.TEMPERATURE)
    tokens = kwargs.get("max_new_tokens", config.MAX_NEW_TOKENS)

    if config.IS_MOCK:
        return MockWatsonxChatModel(
            model_id=resolved_id,
            temperature=temp,
            max_new_tokens=tokens
        )

    return WatsonxChatWrapper(
        model_id=resolved_id,
        temperature=temp,
        max_new_tokens=tokens,
        project_id=config.IBM_WATSONX_PROJECT_ID
    )
