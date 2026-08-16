from chains import (
    format_step,
    format_prompt,
    build_translation_chain,
    build_parallel_analysis_chain,
    build_structured_chain,
    get_model_response
)


def test_runnable_lambda_format_prompt():
    """RunnableLambda should format input dictionary into target string."""
    inputs = {
        "adjective": "funny",
        "content": "cats"
    }
    result = format_step.invoke(inputs)
    assert result == "Adjective: funny, Content: cats"


def test_direct_format_prompt_function():
    """Direct format_prompt execution should match RunnableLambda."""
    inputs = {"adjective": "fast", "content": "cars"}
    assert format_prompt(inputs) == "Adjective: fast, Content: fast".replace("fast", "fast", 1).replace("Content: fast", "Content: cars")


def test_translation_chain_execution():
    """Translation chain should return text result."""
    chain = build_translation_chain("granite")
    response = chain.invoke({
        "input_language": "English",
        "output_language": "Arabic",
        "text": "Hello, how are you?"
    })
    # ChatModel returns AIMessage or string
    content = response.content if hasattr(response, "content") else str(response)
    assert len(content) > 0


def test_runnable_parallel_execution():
    """RunnableParallel should execute summary and translation branches in parallel."""
    parallel_chain = build_parallel_analysis_chain("granite")
    result = parallel_chain.invoke({
        "content": "LangChain provides modular components for building GenAI applications.",
        "input_language": "English",
        "output_language": "Arabic",
        "text": "Hello, how are you?"
    })
    assert "summary" in result
    assert "translation" in result


def test_get_model_response():
    """get_model_response should return validated dict with summary, sentiment, and response."""
    result = get_model_response(
        model_name="granite",
        user_message="I received the wrong product."
    )
    assert isinstance(result, dict)
    assert "summary" in result
    assert "sentiment" in result
    assert "response" in result
    assert 0 <= result["sentiment"] <= 100
