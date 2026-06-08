from retrieval.vector_store import vector_store
from utils.logger import get_logger

logger = get_logger(__name__)


class Retriever:
    def __init__(self, k: int = 4):
        self.k = k

    def retrieve(self, query: str) -> str:
        results = vector_store.search(query, k=self.k)
        if not results:
            return ""
        context = "\n\n".join([r["text"] for r in results])
        logger.info(f"Retrieved {len(results)} chunks for query: {query[:60]}")
        return context


retriever = Retriever()
