from prompts import (
    get_sample_messages,
    translation_prompt_template,
    few_shot_prompt_template
)
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage


def test_get_sample_messages():
    """get_sample_messages should return 4 messages with proper types."""
    messages = get_sample_messages()
    assert len(messages) == 4
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)
    assert isinstance(messages[2], AIMessage)
    assert isinstance(messages[3], HumanMessage)


def test_translation_prompt_template():
    """translation_prompt_template should format messages correctly."""
    messages = translation_prompt_template.format_messages(
        input_language="English",
        output_language="Arabic",
        text="Hello, how are you?"
    )
    assert len(messages) == 2
    assert "English" in messages[0].content
    assert "Arabic" in messages[0].content
    assert "Hello, how are you?" in messages[1].content


def test_few_shot_prompt_template():
    """few_shot_prompt_template should include prefix, examples, and target input."""
    formatted = few_shot_prompt_template.format(input="sing")
    assert "see" in formatted and "saw" in formatted
    assert "go" in formatted and "went" in formatted
    assert "run" in formatted and "ran" in formatted
    assert "Input: sing" in formatted
