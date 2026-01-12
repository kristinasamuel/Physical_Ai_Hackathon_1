from fastapi import APIRouter, HTTPException, Depends
from typing import List
import logging

from src.models.response import AgentResponse
from src.services.qdrant_service import QdrantService
from src.services.unified_embedding_service import UnifiedEmbeddingService
from src.services.document_processor import DocumentProcessor
from src.config.settings import settings

logger = logging.getLogger(__name__)
router = APIRouter()

@router.post("/ingest", summary="Ingest textbook documents into vector database")
async def ingest_documents():
    """
    Read all .md files from the configured path, convert to plain text,
    chunk them, create embeddings using the configured embedding provider (Cohere by default),
    and store vectors in Qdrant. This endpoint is idempotent - it won't duplicate chunks that already exist.
    """
    try:
        # Initialize services
        qdrant_service = QdrantService()
        embedding_service = UnifiedEmbeddingService()  # Use the unified service that defaults to Cohere
        document_processor = DocumentProcessor(embedding_service)

        # Process all documents from the configured path
        chunks = document_processor.process_all_documents()

        # Filter out chunks that already exist in the database
        new_chunks = []
        for chunk in chunks:
            if not qdrant_service.check_chunk_exists(chunk.chunk_text):
                new_chunks.append(chunk)
            else:
                logger.info(f"Chunk already exists in database, skipping: {chunk.chunk_id}")

        if new_chunks:
            # Store the new chunks in Qdrant
            success = qdrant_service.store_chunks(new_chunks)

            if success:
                logger.info(f"Successfully ingested {len(new_chunks)} new document chunks")
                return {
                    "message": f"Successfully ingested {len(new_chunks)} new document chunks",
                    "total_chunks_processed": len(chunks),
                    "new_chunks_stored": len(new_chunks)
                }
            else:
                logger.error("Failed to store chunks in Qdrant")
                raise HTTPException(status_code=500, detail="Failed to store document chunks in vector database")
        else:
            logger.info("No new documents to ingest - all chunks already exist in database")
            return {
                "message": "No new documents to ingest - all chunks already exist in database",
                "total_chunks_processed": len(chunks),
                "new_chunks_stored": 0
            }

    except Exception as e:
        logger.error(f"Error during document ingestion: {e}")
        raise HTTPException(status_code=500, detail=f"Error during document ingestion: {str(e)}")