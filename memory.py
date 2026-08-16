from typing import Dict, List
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage

try:
    from langchain_community.chat_message_histories import ChatMessageHistory
except ImportError:
    try:
        from langchain.memory import ChatMessageHistory
    except ImportError:
        from langchain_core.chat_history import InMemoryChatMessageHistory as ChatMessageHistory

# In-memory store for session histories
_session_histories: Dict[str, ChatMessageHistory] = {}


def get_session_history(session_id: str = "default") -> ChatMessageHistory:
    """
    Retrieves or creates a ChatMessageHistory instance for a given session.
    """
    if session_id not in _session_histories:
        _session_histories[session_id] = ChatMessageHistory()
    return _session_histories[session_id]


def clear_session_history(session_id: str = "default") -> None:
    """Clears history for a specific session."""
    if session_id in _session_histories:
        _session_histories[session_id].clear()


def demonstrate_memory() -> List[BaseMessage]:
    """
    Demonstrates conversational memory message management matching Step 14 in curriculum.
    """
    history = ChatMessageHistory()
    history.add_ai_message("Hi! How can I help you today?")
    history.add_user_message("What is the capital of France?")
    return history.messages
