from sentence_transformers import SentenceTransformer
from utils.config import config
from utils.logger import get_logger
import numpy as np

logger = get_logger(__name__)


class Embedder:
    def __init__(self):
        logger.info(f"Loading embedding model: {config.EMBED_MODEL}")
        self.model = SentenceTransformer(config.EMBED_MODEL)

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode([text], convert_to_numpy=True, show_progress_bar=False)[0]


embedder = Embedder()
