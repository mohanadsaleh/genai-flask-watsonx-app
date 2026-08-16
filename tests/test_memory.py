from memory import (
    get_session_history,
    clear_session_history,
    demonstrate_memory
)
from langchain_core.messages import AIMessage, HumanMessage


def test_demonstrate_memory():
    """demonstrate_memory should produce two messages: one AI, one Human."""
    messages = demonstrate_memory()
    assert len(messages) == 2
    assert isinstance(messages[0], AIMessage)
    assert messages[0].content == "Hi! How can I help you today?"
    assert isinstance(messages[1], HumanMessage)
    assert messages[1].content == "What is the capital of France?"


def test_session_history_isolation():
    """Different session IDs should have independent message histories."""
    sess1 = get_session_history("user-1")
    sess2 = get_session_history("user-2")

    clear_session_history("user-1")
    clear_session_history("user-2")

    sess1.add_user_message("Message from user 1")
    sess2.add_user_message("Message from user 2")

    assert len(sess1.messages) == 1
    assert sess1.messages[0].content == "Message from user 1"

    assert len(sess2.messages) == 1
    assert sess2.messages[0].content == "Message from user 2"
