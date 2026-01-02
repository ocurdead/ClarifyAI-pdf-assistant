from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List
from config import settings


class EmbeddingService:
    def __init__(self):
        self.model = SentenceTransformer(settings.embedding_model)

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        embeddings = self.model.encode(texts, show_progress_bar=False)
        return embeddings

    def generate_embedding(self, text: str) -> np.ndarray:
        embedding = self.model.encode([text], show_progress_bar=False)
        return embedding[0]
