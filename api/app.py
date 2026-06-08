from fastapi import FastAPI
from api.routes import router

app = FastAPI(
    title="SocraticOS",
    description="Multi-Agent AI Tutoring System using LangGraph, FAISS, and HuggingFace",
    version="1.0.0",
)

app.include_router(router, prefix="/api/v1")
