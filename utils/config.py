from dotenv import load_dotenv
import os

load_dotenv()


class Config:
    HF_TOKEN: str = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")
    EMBED_MODEL: str = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "HuggingFaceH4/zephyr-7b-beta")
    FAISS_INDEX_PATH: str = os.getenv("FAISS_INDEX_PATH", "data/faiss_index")
    MAX_TOKENS: int = int(os.getenv("MAX_TOKENS", 512))
    TEMPERATURE: float = float(os.getenv("TEMPERATURE", 0.7))
    MAX_ITERATIONS: int = 5


config = Config()
