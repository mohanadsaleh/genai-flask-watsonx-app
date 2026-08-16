from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    BaseMessage
)
from langchain_core.prompts import (
    PromptTemplate,
    ChatPromptTemplate,
    FewShotPromptTemplate
)
from parser import get_json_format_instructions


# 1. Standard Multi-turn Conversation Messages
def get_sample_messages() -> list[BaseMessage]:
    """Returns a demonstration list of conversation messages."""
    return [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content="What is Python?"),
        AIMessage(content="Python is a high-level, general-purpose programming language."),
        HumanMessage(content="What is it used for?")
    ]


# 2. Reusable Language Translation Prompt Template
translation_prompt_template = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert translator. You translate {input_language} to {output_language}."
    ),
    (
        "human",
        "{text}"
    )
])


# 3. Few-Shot Prompt Template
few_shot_examples = [
    {"input": "see", "output": "saw"},
    {"input": "go", "output": "went"},
    {"input": "run", "output": "ran"},
]

example_prompt = PromptTemplate(
    input_variables=["input", "output"],
    template="Input: {input}\nOutput: {output}"
)

few_shot_prompt_template = FewShotPromptTemplate(
    examples=few_shot_examples,
    example_prompt=example_prompt,
    prefix="Give the past tense of the following verbs:\n",
    suffix="\nInput: {input}\nOutput:",
    input_variables=["input"]
)


# 4. Summary Prompt Template (for parallel runnable)
summary_prompt_template = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a concise executive summarizer. Summarize the provided content in one short sentence."
    ),
    (
        "human",
        "{content}"
    )
])


# 5. Customer Service Structured Analysis Prompt Template
structured_analysis_prompt_template = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an AI customer support triage specialist.\n"
        "Analyze the customer's input, calculate an integer sentiment score from 0 (very negative) to 100 (very positive),\n"
        "provide a concise 1-sentence summary, and write a polite, helpful resolution response.\n\n"
        "{format_instructions}"
    ),
    (
        "human",
        "Customer message:\n{user_message}"
    )
]).partial(format_instructions=get_json_format_instructions())
