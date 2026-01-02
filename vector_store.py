import faiss
import numpy as np
import json
import os
from typing import List, Dict, Tuple
from config import settings


class VectorStore:
    def __init__(self):
        self.index = None
        self.metadata = []
        self.dimension = 384
        self._ensure_data_directory()

    def _ensure_data_directory(self):
        os.makedirs(os.path.dirname(settings.faiss_index_path), exist_ok=True)

    def create_index(self, embeddings: np.ndarray, metadata: List[Dict[str, any]]):
        if embeddings.shape[0] == 0:
            raise ValueError("No embeddings provided")
        
        self.dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(self.dimension)
        self.index.add(embeddings.astype('float32'))
        self.metadata = metadata
        self.save()

    def add_embeddings(self, embeddings: np.ndarray, metadata: List[Dict[str, any]]):
        if self.index is None:
            self.create_index(embeddings, metadata)
        else:
            self.index.add(embeddings.astype('float32'))
            self.metadata.extend(metadata)
            self.save()

    def search(self, query_embedding: np.ndarray, k: int = 5) -> Tuple[List[float], List[Dict[str, any]]]:
        if self.index is None or self.index.ntotal == 0:
            return [], []
        
        query_embedding = query_embedding.reshape(1, -1).astype('float32')
        distances, indices = self.index.search(query_embedding, min(k, self.index.ntotal))
        
        distances = distances[0].tolist()
        indices = indices[0].tolist()
        
        similarities = [1 / (1 + dist) for dist in distances]
        
        results = []
        result_similarities = []
        for idx, similarity in zip(indices, similarities):
            if idx < len(self.metadata):
                results.append(self.metadata[idx])
                result_similarities.append(similarity)
        
        return result_similarities, results

    def save(self):
        if self.index is not None:
            faiss.write_index(self.index, settings.faiss_index_path)
        
        with open(settings.metadata_path, 'w') as f:
            json.dump(self.metadata, f)

    def load(self):
        if os.path.exists(settings.faiss_index_path):
            self.index = faiss.read_index(settings.faiss_index_path)
        
        if os.path.exists(settings.metadata_path):
            with open(settings.metadata_path, 'r') as f:
                self.metadata = json.load(f)

    def clear(self):
        self.index = None
        self.metadata = []
        if os.path.exists(settings.faiss_index_path):
            os.remove(settings.faiss_index_path)
        if os.path.exists(settings.metadata_path):
            os.remove(settings.metadata_path)
