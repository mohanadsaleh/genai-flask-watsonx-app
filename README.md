# 🚀 GenAI Flask Application (IBM watsonx.ai + LangChain)

A comprehensive, production-ready educational Generative AI project built with **Python**, **Flask**, **IBM watsonx.ai**, **LangChain (LCEL)**, **Pydantic**, and **Pandas**.

---

## 📌 Overview

This project demonstrates the complete lifecycle of a Generative AI application:
- **REST API** with Flask (`GET /`, `POST /generate`).
- **Foundation Models Integration** with IBM watsonx.ai (`ibm/granite-4-h-small`, `ibm-mistralai/mixtral-8x7b-instruct-v01`).
- **LangChain Expression Language (LCEL)** chains (`prompt | model | parser`).
- **Structured JSON Output** validated via Pydantic schemas.
- **Advanced LangChain concepts**: `ChatPromptTemplate`, `FewShotPromptTemplate`, `RunnableLambda`, `RunnableParallel`, `ChatMessageHistory`, and `Pandas DataFrame Agent`.
- **Offline / Mock Mode** support enabling 100% reproducible local execution and automated testing without requiring live cloud API keys.

---

## 🏗️ Architecture Flow

```text
Client Request (POST /generate)
       ↓
1. Flask API (app.py) — Request validation & HTTP handling
       ↓
2. LangChain LCEL Pipeline (chains.py)
       ↓
3. Prompt Template (prompts.py) — Dynamic prompt formatting with instructions
       ↓
4. Foundation Model (model.py) — IBM watsonx.ai / Mock fallback
       ↓
5. Output Parser (parser.py) — JsonOutputParser
       ↓
6. Pydantic Validation (AIResponse Schema) — Enforces bounds & data integrity
       ↓
Client Response (Structured JSON - HTTP 200)
```

---

## 📂 Project Structure

```text
genai_flask_app/
│
├── app.py                 # Flask REST API endpoints (GET /, POST /generate)
├── config.py              # Centralized environment & credentials configuration
├── model.py               # IBM watsonx.ai integration & offline mock provider
├── prompts.py             # Chat templates, Few-Shot prompts, and messages
├── parser.py              # Pydantic schemas & LangChain output parsers
├── chains.py              # LCEL chains, RunnableLambda, RunnableParallel
├── memory.py              # Conversational chat history management
├── agents.py              # LangChain Pandas DataFrame Agent
│
├── data/
│   └── data.csv           # E-commerce dataset for Pandas Agent demo
│
├── tests/
│   ├── conftest.py        # Pytest setup & sys.path configuration
│   ├── test_api.py        # Flask API test cases
│   ├── test_parser.py     # Parser unit tests
│   ├── test_pydantic.py   # Pydantic schema validation tests
│   ├── test_chains.py     # LCEL & Runnable tests
│   ├── test_memory.py     # Memory tests
│   ├── test_prompts.py    # Prompt templates tests
│   └── test_agents.py     # Pandas agent tests
│
├── docs/
│   └── practical.md       # Notion-ready practical curriculum guide
│
├── requirements.txt       # Dependencies
├── .env.example           # Example environment configuration
├── .gitignore             # Git ignore rules
├── pytest.ini             # Pytest configuration
└── README.md              # Project documentation
```

---

## ⚡ Quick Start & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/mohanadsaleh/genai-flask-watsonx-app.git
cd genai-flask-watsonx-app
```

### 2. Set Up Virtual Environment

**Windows:**
```powershell
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
*(Optional)* Add your IBM watsonx.ai credentials in `.env`:
```env
IBM_WATSONX_API_KEY=your_api_key_here
IBM_WATSONX_URL=https://us-south.ml.cloud.ibm.com
IBM_WATSONX_PROJECT_ID=your_project_id_here
```
> **Note:** If no API key is provided, the application automatically runs in **Mock Mode** (`MOCK_LLM=auto`), allowing complete testing and demonstration offline.

---

## 🚀 Running the Application

### Start the Flask Server
```bash
python app.py
```
The server will start at: `http://127.0.0.1:5000`

---

## 🧪 Testing the API

### 1. Health Check (`GET /`)
```bash
curl http://127.0.0.1:5000/
```
**Response:**
```text
Hello, World!
```

### 2. GenAI Inference (`POST /generate`)

**cURL Request:**
```bash
curl -X POST http://127.0.0.1:5000/generate \
  -H "Content-Type: application/json" \
  -d '{"model": "granite", "message": "I received the wrong product."}'
```

**PowerShell Request:**
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:5000/generate" -Method Post -ContentType "application/json" -Body '{"model": "granite", "message": "I received the wrong product."}'
```

**Expected JSON Response:**
```json
{
  "summary": "The customer reported receiving the wrong product.",
  "sentiment": 20,
  "response": "We deeply apologize for the mix-up and will expedite the correct item or process a full refund right away."
}
```

---

## 🧪 Running Automated Tests

Run the full automated test suite with `pytest`:
```bash
pytest -v
```

All **25 tests** cover:
- Flask endpoint status codes and error validation (400 / 200).
- Pydantic schema validation (bounds 0-100 for sentiment).
- Comma-separated list and JSON output parsers.
- LCEL sequential chains, `RunnableLambda`, and `RunnableParallel`.
- Conversational chat memory message preservation.
- Pandas agent natural language queries.

---

## 📖 Practical Guide
For step-by-step educational code snippets ready to be copied directly to Notion, see [docs/practical.md](docs/practical.md).

---

## 📄 License
MIT License
