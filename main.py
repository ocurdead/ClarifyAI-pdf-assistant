from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import os
import shutil
from models import QueryRequest, QueryResponse, UploadResponse, HealthResponse
from rag_pipeline import RAGPipeline
from config import settings

app = FastAPI(
    title="RAG System with Hallucination Prevention",
    description="Production-grade RAG system with mandatory citations and grounding",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag_pipeline = RAGPipeline()

os.makedirs(settings.upload_dir, exist_ok=True)


@app.post("/upload_pdf", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted")
    
    file_path = os.path.join(settings.upload_dir, file.filename)
    
    try:
        with open(file_path, 'wb') as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        result = rag_pipeline.ingest_pdf(file_path)
        
        return UploadResponse(
            status=result["status"],
            filename=file.filename,
            pages_processed=result["pages_processed"],
            chunks_created=result["chunks_created"]
        )
    
    except Exception as e:
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=500, detail=f"Error processing PDF: {str(e)}")


@app.post("/ask", response_model=QueryResponse)
async def ask_question(request: QueryRequest):
    if not request.question or not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    
    try:
        result = rag_pipeline.query(request.question)
        
        return QueryResponse(
            answer=result["answer"],
            citations=result["citations"],
            confidence=result["confidence"],
            relevant_chunks=result["relevant_chunks"]
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")


@app.get("/health", response_model=HealthResponse)
async def health_check():
    try:
        stats = rag_pipeline.get_stats()
        
        return HealthResponse(
            status="healthy",
            total_documents=stats["total_documents"],
            total_chunks=stats["total_chunks"],
            embedding_model=stats["embedding_model"],
            llm_model=stats["llm_model"]
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Health check failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)