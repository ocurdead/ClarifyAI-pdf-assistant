from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    groq_api_key: str
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_model: str = "llama-3.3-70b-versatile"
    chunk_size: int = 500
    chunk_overlap: int = 50
    similarity_threshold: float = 0.3
    top_k_results: int = 5
    max_tokens: int = 1024
    temperature: float = 0.1
    faiss_index_path: str = "data/faiss_index"
    metadata_path: str = "data/metadata.json"
    upload_dir: str = "data/uploads"

    class Config:
        env_file = ".env"
        case_sensitive = False


settings = Settings()
