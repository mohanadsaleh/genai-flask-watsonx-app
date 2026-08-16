from typing import Any, Dict
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough
)
from model import get_chat_model
from parser import (
    AIResponse,
    json_parser,
    csv_parser
)
from prompts import (
    translation_prompt_template,
    summary_prompt_template,
    structured_analysis_prompt_template,
    few_shot_prompt_template
)


# -------------------------------------------------------------
# 1. Sequential LCEL Chains
# -------------------------------------------------------------
def build_translation_chain(model_name: str = None):
    """Builds a translation chain: prompt -> model -> string."""
    model = get_chat_model(model_name)
    return translation_prompt_template | model


def build_csv_chain(model_name: str = None):
    """Builds a chain with CommaSeparatedListOutputParser."""
    model = get_chat_model(model_name)
    return translation_prompt_template | model | csv_parser


# -------------------------------------------------------------
# 2. RunnableLambda
# -------------------------------------------------------------
def format_prompt(inputs: dict) -> str:
    """Formats prompt string from dictionary inputs."""
    return f"Adjective: {inputs['adjective']}, Content: {inputs['content']}"


format_step = RunnableLambda(format_prompt)


# -------------------------------------------------------------
# 3. RunnableParallel
# -------------------------------------------------------------
def build_parallel_analysis_chain(model_name: str = None):
    """
    Builds a parallel execution chain performing summary and translation in parallel.
    """
    model = get_chat_model(model_name)
    return RunnableParallel({
        "summary": summary_prompt_template | model,
        "translation": translation_prompt_template | model
    })


# -------------------------------------------------------------
# 4. Complete Structured AI Response Chain (Step 20 & 21)
# -------------------------------------------------------------
def build_structured_chain(model_name: str = None):
    """
    Builds the complete production triage chain:
    Prompt Template -> LLM -> JsonOutputParser -> Pydantic Validation
    """
    model = get_chat_model(model_name)
    return structured_analysis_prompt_template | model | json_parser


def get_model_response(model_name: str, user_message: str) -> Dict[str, Any]:
    """
    Executes the full AI analysis pipeline for customer queries.
    
    Args:
        model_name: e.g. "granite", "mixtral", "ibm/granite-4-h-small"
        user_message: Raw text from customer
        
    Returns:
        dict containing 'summary', 'sentiment', and 'response' validated by AIResponse.
    """
    chain = build_structured_chain(model_name=model_name)
    raw_result = chain.invoke({
        "user_message": user_message
    })

    # Enforce Pydantic validation
    validated = AIResponse(**raw_result)
    return validated.model_dump()
