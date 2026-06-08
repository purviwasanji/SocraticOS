import pytest
import numpy as np
from unittest.mock import patch, MagicMock


def test_embedder_returns_numpy_array():
    with patch("retrieval.embedder.SentenceTransformer") as MockModel:
        instance = MockModel.return_value
        instance.encode.return_value = np.random.rand(2, 384).astype(np.float32)
        from retrieval.embedder import Embedder
        emb = Embedder()
        result = emb.embed(["hello", "world"])
        assert result.shape == (2, 384)


def test_retriever_returns_empty_on_no_index():
    with patch("retrieval.retriever.vector_store") as mock_store:
        mock_store.search.return_value = []
        from retrieval.retriever import Retriever
        r = Retriever()
        result = r.retrieve("what is gravity?")
        assert result == ""


def test_retriever_joins_results():
    with patch("retrieval.retriever.vector_store") as mock_store:
        mock_store.search.return_value = [
            {"text": "Gravity is a force.", "metadata": {}, "score": 0.1},
            {"text": "It attracts masses.", "metadata": {}, "score": 0.2},
        ]
        from retrieval.retriever import Retriever
        r = Retriever()
        result = r.retrieve("gravity")
        assert "Gravity is a force." in result
        assert "It attracts masses." in result
