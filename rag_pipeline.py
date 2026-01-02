from typing import Dict, List
from pdf_processor import PDFProcessor
from embedding_service import EmbeddingService
from vector_store import VectorStore
from llm_service import LLMService
from config import settings
import numpy as np


class RAGPipeline:
    def __init__(self):
        self.pdf_processor = PDFProcessor()
        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStore()
        self.llm_service = LLMService()
        self.vector_store.load()

    def ingest_pdf(self, pdf_path: str) -> Dict[str, any]:
        pages_data = self.pdf_processor.extract_text_from_pdf(pdf_path)
        
        if not pages_data:
            raise ValueError("No text extracted from PDF")
        
        chunks = self.pdf_processor.chunk_text(
            pages_data,
            settings.chunk_size,
            settings.chunk_overlap
        )
        
        if not chunks:
            raise ValueError("No chunks created from PDF")
        
        texts = [chunk['text'] for chunk in chunks]
        embeddings = self.embedding_service.generate_embeddings(texts)
        
        self.vector_store.add_embeddings(embeddings, chunks)
        
        return {
            "status": "success",
            "pages_processed": len(pages_data),
            "chunks_created": len(chunks)
        }

    def query(self, question: str) -> Dict[str, any]:
        query_embedding = self.embedding_service.generate_embedding(question)
        
        similarities, results = self.vector_store.search(
            query_embedding,
            k=settings.top_k_results
        )
        
        if not results:
            return {
                "answer": "No documents have been indexed yet. Please upload documents first.",
                "citations": [],
                "confidence": "none",
                "relevant_chunks": []
            }
        
        filtered_results = []
        for similarity, result in zip(similarities, results):
            if similarity >= settings.similarity_threshold:
                filtered_results.append(result)
        
        if not filtered_results:
            return {
                "answer": "I cannot answer this question as the available documents do not contain relevant information (similarity threshold not met).",
                "citations": [],
                "confidence": "none",
                "relevant_chunks": []
            }
        
        llm_response = self.llm_service.generate_answer(question, filtered_results)
        
        llm_response["relevant_chunks"] = filtered_results
        
        return llm_response

    def get_stats(self) -> Dict[str, any]:
        total_chunks = 0
        documents = set()
        
        if self.vector_store.index is not None:
            total_chunks = self.vector_store.index.ntotal
        
        for metadata in self.vector_store.metadata:
            documents.add(metadata['document'])
        
        return {
            "total_documents": len(documents),
            "total_chunks": total_chunks,
            "embedding_model": settings.embedding_model,
            "llm_model": settings.llm_model
        }
