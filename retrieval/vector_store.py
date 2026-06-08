import faiss
import numpy as np
import pickle
import os
from retrieval.embedder import embedder
from utils.config import config
from utils.logger import get_logger

logger = get_logger(__name__)


class VectorStore:
    def __init__(self):
        self.index = None
        self.documents = []
        self.metadata = []
        self._init_index()

    def _init_index(self):
        idx_file = f"{config.FAISS_INDEX_PATH}.index"
        doc_file = f"{config.FAISS_INDEX_PATH}.pkl"
        if os.path.exists(idx_file) and os.path.exists(doc_file):
            self.index = faiss.read_index(idx_file)
            with open(doc_file, "rb") as f:
                data = pickle.load(f)
                self.documents = data["documents"]
                self.metadata = data["metadata"]
            logger.info(f"Loaded FAISS index with {len(self.documents)} documents")
        else:
            dim = 384
            self.index = faiss.IndexFlatL2(dim)
            logger.info("Initialized new FAISS index")

    def add_documents(self, texts: list[str], metadata: list[dict] = None):
        vectors = embedder.embed(texts)
        vectors = np.array(vectors, dtype=np.float32)
        self.index.add(vectors)
        self.documents.extend(texts)
        self.metadata.extend(metadata or [{} for _ in texts])
        self._save()
        logger.info(f"Added {len(texts)} documents. Total: {len(self.documents)}")

    def search(self, query: str, k: int = 4) -> list[dict]:
        if self.index.ntotal == 0:
            return []
        vec = embedder.embed_query(query).reshape(1, -1).astype(np.float32)
        distances, indices = self.index.search(vec, min(k, self.index.ntotal))
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx != -1:
                results.append({
                    "text": self.documents[idx],
                    "metadata": self.metadata[idx],
                    "score": float(dist)
                })
        return results

    def _save(self):
        os.makedirs(os.path.dirname(config.FAISS_INDEX_PATH), exist_ok=True)
        faiss.write_index(self.index, f"{config.FAISS_INDEX_PATH}.index")
        with open(f"{config.FAISS_INDEX_PATH}.pkl", "wb") as f:
            pickle.dump({"documents": self.documents, "metadata": self.metadata}, f)


vector_store = VectorStore()
