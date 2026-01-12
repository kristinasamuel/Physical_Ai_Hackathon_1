from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import logging

# Handle both direct execution and module execution
try:
    from .api.routes import ingest, query, chat
    from .config.settings import settings
except ImportError:
    from src.api.routes import ingest, query, chat
    from src.config.settings import settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app instance
app = FastAPI(
    title="RAG Chatbot for Physical AI & Humanoid Robotics Textbook",
    description="A Retrieval-Augmented Generation (RAG) system that allows users to query the Physical AI & Humanoid Robotics textbook using natural language",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000","https://physical-ai-humanoid-robotics-text-book.vercel.app/"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["GET","POST","PUT","DELETE"],
    allow_headers=["X-API-Key","Content-Type","Authorization"],
)

# Include API routes
app.include_router(ingest.router, prefix="/api", tags=["ingestion"])
app.include_router(query.router, prefix="/api", tags=["query"])
app.include_router(chat.router, prefix="/api", tags=["chat"])

@app.get("/")
async def root():
    """
    Root endpoint for health check
    """
    return {
        "message": "RAG Chatbot API for Physical AI & Humanoid Robotics Textbook",
        "status": "running",
        "api_docs": "/docs"
    }

@app.get("/health")
async def health_check():
    """
    Health check endpoint
    """
    return {
        "status": "healthy",
        "message": "RAG Chatbot API is running"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=True
    )