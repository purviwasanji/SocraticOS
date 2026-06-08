# SocraticOS — Multi-Agent AI Tutoring System

An agentic AI application using **LangGraph**, **FAISS**, **HuggingFace**, and **FastAPI** that delivers adaptive Socratic learning workflows.

## Architecture

```
SocraticOS/
├── agents/
│   ├── llm_client.py        # HuggingFace Inference API
│   ├── retrieval_agent.py   # Fetches RAG context from FAISS
│   ├── socratic_agent.py    # Generates Socratic questions
│   ├── assessment_agent.py  # Evaluates student comprehension
│   └── response_agent.py    # Composes final tutor message
├── graph/
│   └── workflow.py          # LangGraph StateGraph orchestration
├── retrieval/
│   ├── embedder.py          # HuggingFace sentence embeddings
│   ├── vector_store.py      # FAISS index management
│   └── retriever.py         # RAG retrieval interface
├── api/
│   ├── app.py               # FastAPI application factory
│   └── routes.py            # /chat, /ingest, /health endpoints
├── models/
│   ├── state.py             # LangGraph AgentState TypedDict
│   └── schemas.py           # Pydantic request/response schemas
├── utils/
│   ├── config.py            # Environment config
│   └── logger.py            # Structured logging
├── data/
│   └── documents/
│       └── seed_knowledge.py
├── tests/
│   ├── test_agents.py
│   ├── test_retrieval.py
│   └── test_api.py
├── main.py
├── requirements.txt
└── .env.example
```

## Agent Flow (LangGraph)

```
[retrieval_agent] → [socratic_agent] → [assessment_agent] → [response_agent] → END
```

## Setup

```bash
git clone https://github.com/<your-username>/SocraticOS.git
cd SocraticOS

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt

cp .env.example .env
# Edit .env and add your HUGGINGFACEHUB_API_TOKEN
```

## Seed Knowledge Base

```bash
python data/documents/seed_knowledge.py
```

## Run

```bash
python main.py
```

API available at: `http://localhost:8000`  
Docs at: `http://localhost:8000/docs`

## API Usage

**Chat with the tutor:**
```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "session-1",
    "topic": "Newton Laws of Motion",
    "student_response": "Force makes things move.",
    "conversation_history": []
  }'
```

**Ingest new documents:**
```bash
curl -X POST http://localhost:8000/api/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "texts": ["Your knowledge text here."],
    "metadata": [{"source": "textbook"}]
  }'
```

## Run Tests

```bash
pytest tests/ -v
```

## Tech Stack

| Component | Library |
|---|---|
| Agent Orchestration | LangGraph |
| Vector Search | FAISS |
| Embeddings | sentence-transformers |
| LLM | HuggingFace Inference API |
| Backend | FastAPI + Uvicorn |
| Validation | Pydantic v2 |
