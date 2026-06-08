import httpx
from utils.config import config
from utils.logger import get_logger

logger = get_logger(__name__)

HF_API_URL = f"https://api-inference.huggingface.co/models/{config.LLM_MODEL}"


def call_llm(prompt: str, max_new_tokens: int = None) -> str:
    headers = {"Authorization": f"Bearer {config.HF_TOKEN}"}
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": max_new_tokens or config.MAX_TOKENS,
            "temperature": config.TEMPERATURE,
            "do_sample": True,
            "return_full_text": False,
        }
    }
    try:
        with httpx.Client(timeout=60.0) as client:
            response = client.post(HF_API_URL, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()
            if isinstance(data, list) and data:
                return data[0].get("generated_text", "").strip()
            return str(data)
    except Exception as e:
        logger.error(f"LLM call failed: {e}")
        return "I encountered an issue generating a response. Please try again."
