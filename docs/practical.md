# 🛠️ Practical — GenAI Application Development

## 1. Project Setup

### Create Project Directory

```bash
mkdir genai_flask_app
cd genai_flask_app
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

**macOS / Linux**

```bash
source venv/bin/activate
```

**Windows**

```bash
venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 2. Flask — Hello World

```python
from flask import Flask

app = Flask(__name__)

@app.route("/")
def hello_world():
    return "Hello, World!"

if __name__ == "__main__":
    app.run(debug=True)
```

### Run

```bash
python app.py
```

### Output

```text
 * Running on http://127.0.0.1:5000
```

---

## 3. Flask — JSON API

```python
from flask import Flask, request, jsonify

app = Flask(__name__)

@app.route("/generate", methods=["POST"])
def generate():
    data = request.json
    message = data.get("message")

    if not message:
        return jsonify({
            "error": "Message is required"
        }), 400

    return jsonify({
        "message": message
    })

if __name__ == "__main__":
    app.run(debug=True)
```

### Request

```json
{
  "message": "Hello AI"
}
```

### Response

```json
{
  "message": "Hello AI"
}
```

---

## 4. Connect to IBM watsonx.ai

```python
from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames

credentials = Credentials(
    url="https://us-south.ml.cloud.ibm.com",
    api_key="YOUR_API_KEY"
)

params = {
    GenTextParamsMetaNames.DECODING_METHOD: "greedy",
    GenTextParamsMetaNames.MAX_NEW_TOKENS: 100
}

model = ModelInference(
    model_id="ibm/granite-4-h-small",
    params=params,
    credentials=credentials,
    project_id="skills-network"
)
```

---

## 5. Generate Text

```python
prompt = """
Only reply with the answer.

What is the capital of Canada?
"""

response = model.generate(prompt)

print(
    response["results"][0]["generated_text"]
)
```

### Output

```text
Ottawa
```

---

## 6. Model Parameters

```python
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames

params = {
    GenTextParamsMetaNames.DECODING_METHOD: "greedy",
    GenTextParamsMetaNames.MAX_NEW_TOKENS: 100,
    GenTextParamsMetaNames.TEMPERATURE: 0.5
}
```

---

## 7. LangChain — Model

```python
from ibm_watsonx_ai.foundation_models import ModelInference

parameters = {
    "max_new_tokens": 100,
    "temperature": 0.5,
}

model = ModelInference(
    model_id="ibm-mistralai/mixtral-8x7b-instruct-v01",
    params=parameters,
    credentials={
        "url": "https://us-south.ml.cloud.ibm.com",
        "apikey": "YOUR_API_KEY"
    },
    project_id="skills-network"
)
```

---

## 8. Generate Text with LangChain

```python
prompt = """
Generate a new sales approach
for a software product.
"""

response = model.generate_text(
    prompt=prompt
)

print(response)
```

---

## 9. Messages

```python
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage
)

messages = [
    SystemMessage(
        content="You are a helpful assistant."
    ),
    HumanMessage(
        content="What is Python?"
    ),
    AIMessage(
        content="Python is a programming language."
    ),
    HumanMessage(
        content="What is it used for?"
    )
]
```

---

## 10. ChatPromptTemplate

```python
from langchain_core.prompts import ChatPromptTemplate

template = ChatPromptTemplate.from_messages([
    (
        "system",
        "You translate {input_language} to {output_language}."
    ),
    (
        "human",
        "{text}"
    )
])

prompt = template.format_messages(
    input_language="English",
    output_language="Arabic",
    text="Hello, how are you?"
)

print(prompt)
```

---

## 11. Few-Shot Prompt

```python
from langchain_core.prompts import PromptTemplate, FewShotPromptTemplate

examples = [
    {"input": "see", "output": "saw"},
    {"input": "go", "output": "went"},
    {"input": "run", "output": "ran"}
]

example_prompt = PromptTemplate(
    input_variables=["input", "output"],
    template="Input: {input}\nOutput: {output}"
)

few_shot_prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
    prefix="Give the past tense of the following verbs:\n",
    suffix="\nInput: {input}\nOutput:",
    input_variables=["input"]
)

print(few_shot_prompt.format(input="sing"))
```

### Output

```text
Give the past tense of the following verbs:

Input: see
Output: saw

Input: go
Output: went

Input: run
Output: ran

Input: sing
Output:
```

---

## 12. Output Parser

```python
from langchain_core.output_parsers import CommaSeparatedListOutputParser

output_parser = CommaSeparatedListOutputParser()

output = "Python, JavaScript, C++, Java, Go"

result = output_parser.parse(output)

print(result)
```

### Output

```python
[
    "Python",
    "JavaScript",
    "C++",
    "Java",
    "Go"
]
```

---

## 13. Sequential / Runnable Chain

```python
from model import get_chat_model
from prompts import translation_prompt_template
from parser import csv_parser

model = get_chat_model("granite")

chain = (
    translation_prompt_template
    | model
    | csv_parser
)

result = chain.invoke({
    "input_language": "English",
    "output_language": "Arabic",
    "text": "Python, JavaScript, Go"
})

print(result)
```

---

## 14. Memory

```python
from langchain_community.chat_message_histories import ChatMessageHistory

history = ChatMessageHistory()

history.add_ai_message(
    "Hi! How can I help you today?"
)

history.add_user_message(
    "What is the capital of France?"
)

messages = history.messages

print(messages)
```

---

## 15. RunnableLambda

```python
from langchain_core.runnables import RunnableLambda

def format_prompt(inputs):
    return (
        f"Adjective: {inputs['adjective']}, "
        f"Content: {inputs['content']}"
    )

format_step = RunnableLambda(format_prompt)

result = format_step.invoke({
    "adjective": "funny",
    "content": "cats"
})

print(result)
```

### Output

```text
Adjective: funny, Content: cats
```

---

## 16. RunnableParallel

```python
from langchain_core.runnables import RunnableParallel
from prompts import summary_prompt_template, translation_prompt_template
from model import get_chat_model

model = get_chat_model("granite")

parallel_chain = RunnableParallel({
    "summary": summary_prompt_template | model,
    "translation": translation_prompt_template | model
})

result = parallel_chain.invoke({
    "content": "LangChain enables modular AI pipeline development.",
    "input_language": "English",
    "output_language": "Arabic",
    "text": "Hello, how are you?"
})

print(result)
```

---

## 17. Pandas Agent

```python
import pandas as pd
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
from model import get_chat_model

df = pd.read_csv("data/data.csv")
llm = get_chat_model("granite")

agent = create_pandas_dataframe_agent(
    llm=llm,
    df=df,
    verbose=True,
    allow_dangerous_code=True
)

response = agent.invoke("How many rows are in the data frame?")
print(response)
```

> **Security Note:** `allow_dangerous_code=True` executes Python code directly. Isolate dataframe agents from untrusted public endpoints.

---

## 18. Pydantic Schema

```python
from pydantic import BaseModel, Field, field_validator

class AIResponse(BaseModel):
    summary: str = Field(
        description="Summary of the user's message"
    )
    sentiment: int = Field(
        description="Sentiment score from 0 to 100",
        ge=0,
        le=100
    )
    response: str = Field(
        description="Generated AI response"
    )

    @field_validator("sentiment")
    @classmethod
    def validate_sentiment(cls, v: int) -> int:
        if not (0 <= v <= 100):
            raise ValueError("sentiment must be between 0 and 100")
        return v
```

---

## 19. JsonOutputParser / Structured Output

```python
from langchain_core.output_parsers import JsonOutputParser
from parser import AIResponse

json_parser = JsonOutputParser(
    pydantic_object=AIResponse
)

format_instructions = json_parser.get_format_instructions()

print(format_instructions)
```

---

## 20. Complete LangChain Chain

```python
from prompts import structured_analysis_prompt_template
from model import get_chat_model
from parser import json_parser, AIResponse

model = get_chat_model("granite")

chain = (
    structured_analysis_prompt_template
    | model
    | json_parser
)

result = chain.invoke({
    "user_message": "I received the wrong product."
})

validated_output = AIResponse(**result)
print(validated_output.model_dump())
```

---

## 21. Flask + AI

```python
from flask import Flask, request, jsonify
from chains import get_model_response
from config import config

app = Flask(__name__)

@app.route("/generate", methods=["POST"])
def generate():
    if not request.is_json:
        return jsonify({"error": "Request body must be valid JSON"}), 400

    data = request.get_json()
    model_name = data.get("model")
    user_message = data.get("message")

    if not user_message or not model_name:
        return jsonify({
            "error": "Missing message or model selection"
        }), 400

    try:
        response = get_model_response(
            model_name=str(model_name).strip(),
            user_message=str(user_message).strip()
        )
        return jsonify(response), 200

    except Exception as e:
        return jsonify({
            "error": "Failed to process request."
        }), 500

if __name__ == "__main__":
    app.run(port=config.PORT, debug=config.DEBUG)
```

---

## 22. API Request

### Endpoint

```http
POST /generate HTTP/1.1
Host: 127.0.0.1:5000
Content-Type: application/json
```

### JSON Body

```json
{
  "model": "granite",
  "message": "I received the wrong product."
}
```

---

## 23. API Response

```json
{
  "summary": "The customer reported receiving the wrong product.",
  "sentiment": 20,
  "response": "We deeply apologize for the mix-up and will expedite the correct item or process a full refund right away."
}
```

---

## 24. Final Project Structure

```text
genai_flask_app/
│
├── app.py                 # Flask REST API endpoints (GET /, POST /generate)
├── config.py              # Centralized environment & credentials management
├── model.py               # IBM watsonx.ai integration & offline mock provider
├── prompts.py             # Chat templates, Few-Shot prompts, and messages
├── parser.py              # Pydantic schemas & LangChain output parsers
├── chains.py              # LCEL chains, RunnableLambda, RunnableParallel
├── memory.py              # Conversational chat history management
├── agents.py              # LangChain Pandas DataFrame Agent
│
├── data/
│   └── data.csv           # E-commerce dataset for Pandas Agent
│
├── tests/
│   ├── conftest.py        # Pytest configuration & sys.path setup
│   ├── test_api.py        # Flask API test cases
│   ├── test_parser.py     # Parser unit tests
│   ├── test_pydantic.py   # Pydantic validation tests
│   ├── test_chains.py     # LCEL & Runnable tests
│   ├── test_memory.py     # Memory tests
│   ├── test_prompts.py    # Prompt templates tests
│   └── test_agents.py     # Pandas agent tests
│
├── docs/
│   └── practical.md       # Notion-ready practical curriculum guide
│
├── requirements.txt       # Dependencies
├── .env.example           # Example environment variables
├── .env                   # Local environment configuration
├── .gitignore             # Git ignore rules
└── pytest.ini             # Pytest settings
```

---

## 25. Final Architecture

```text
Client
  ↓
Flask API (app.py)
  ↓
Request Validation (HTTP 400 on error)
  ↓
Model Selection (Granite / Mixtral)
  ↓
ChatPromptTemplate (prompts.py)
  ↓
LangChain LCEL Pipeline (chains.py)
  ↓
IBM watsonx.ai Foundation Model (model.py)
  ↓
JsonOutputParser (parser.py)
  ↓
Pydantic Validation (AIResponse Schema)
  ↓
Structured JSON Response (HTTP 200)
  ↓
Client
```

---

## 26. Testing

### Run All Automated Tests

```bash
pytest -v
```

### Result

```text
============================= 25 passed in 1.56s =============================
```

---

## 27. Running the Project

### Start Flask Server

```bash
python app.py
```

### Test Root Endpoint

```bash
curl http://127.0.0.1:5000/
```

### Test GenAI Endpoint

```bash
curl -X POST http://127.0.0.1:5000/generate \
  -H "Content-Type: application/json" \
  -d '{"model":"granite","message":"I received the wrong product."}'
```
