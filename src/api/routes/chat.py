from fastapi import APIRouter, HTTPException, Depends
from typing import List
import logging

from src.models.query import UserQuery
from src.models.response import AgentResponse
from src.services.qdrant_service import QdrantService
from src.services.unified_embedding_service import UnifiedEmbeddingService
from src.services.rag_agent import RAGAgent
from src.config.settings import settings

logger = logging.getLogger(__name__)
router = APIRouter()

@router.post("/chat", summary="Chat with the textbook knowledge base using configured embeddings (Cohere by default)")
async def chat_with_textbook(user_query: UserQuery):
    """
    Accepts user queries, embeds them using the configured embedding provider (Cohere by default),
    performs semantic search in Qdrant to find relevant textbook chunks, sends chunks to agent,
    and returns responses. If no matching content is found, system responds with
    "This answer is not available in the textbook."
    """
    try:
        # Initialize services with unified embedding service that defaults to Cohere
        qdrant_service = QdrantService()
        embedding_service = UnifiedEmbeddingService()
        rag_agent = RAGAgent()

        # Create embedding for the query using the configured embedding service
        query_embedding = embedding_service.create_query_embedding(user_query.query_text)

        # Update the query object with the embedding
        user_query.query_embedding = query_embedding

        # Search for relevant chunks in Qdrant
        relevant_chunks = qdrant_service.search_chunks(query_embedding, top_k=user_query.top_k)

        # Update the query object with retrieved chunks
        user_query.retrieved_chunks = relevant_chunks

        if not relevant_chunks:
            # No matching content found
            response = AgentResponse.create_response(
                query_id=user_query.query_id,
                response_text="This answer is not available in the textbook.",
                source_documents=[],
                confidence_level=0.0
            )
            logger.info(f"No relevant chunks found for query: {user_query.query_text}")
        else:
            # Get source documents
            source_docs = list(set([chunk.doc_name for chunk in relevant_chunks]))

            # Generate response using the RAG agent
            response_text = rag_agent.generate_response(user_query.query_text, relevant_chunks)

            # Create response with high confidence since we found relevant chunks
            response = AgentResponse.create_response(
                query_id=user_query.query_id,
                response_text=response_text,
                source_documents=source_docs,
                confidence_level=0.9  # High confidence when we have relevant chunks
            )

            logger.info(f"Generated response for query: {user_query.query_text} using {len(relevant_chunks)} chunks")

        return response

    except Exception as e:
        logger.error(f"Error during chat processing: {e}")
        # Check if it's an API key or quota related error
        error_msg = str(e).lower()
        if "api" in error_msg and ("key" in error_msg or "auth" in error_msg or "quota" in error_msg or "rate" in error_msg):
            # Return a specific response instead of raising an HTTPException
            # This will be handled better by the frontend
            response = AgentResponse.create_response(
                query_id=getattr(user_query, 'query_id', 'unknown'),
                response_text="API configuration error. Please check the API key or quota limits.",
                source_documents=[],
                confidence_level=0.0
            )
            return response
        else:
            raise HTTPException(status_code=500, detail=f"Error during chat processing: {str(e)}")


@router.post("/index", summary="Index textbook documents into vector database using configured embeddings (Cohere by default)")
async def index_documents():
    """
    Read all .md files from the configured path, convert to plain text,
    chunk them, create embeddings using the configured embedding provider (Cohere by default),
    and store vectors in Qdrant. This endpoint is idempotent - it won't duplicate chunks that already exist.
    """
    try:
        # Initialize services with unified embedding service that defaults to Cohere
        qdrant_service = QdrantService()
        embedding_service = UnifiedEmbeddingService()

        # Import here to avoid circular imports
        from src.services.document_processor import DocumentProcessor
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
                logger.info(f"Successfully indexed {len(new_chunks)} new document chunks using Cohere embeddings")
                return {
                    "message": f"Successfully indexed {len(new_chunks)} new document chunks using Cohere embeddings",
                    "total_chunks_processed": len(chunks),
                    "new_chunks_stored": len(new_chunks)
                }
            else:
                logger.error("Failed to store chunks in Qdrant")
                raise HTTPException(status_code=500, detail="Failed to store document chunks in vector database")
        else:
            logger.info("No new documents to index - all chunks already exist in database")
            return {
                "message": "No new documents to index - all chunks already exist in database",
                "total_chunks_processed": len(chunks),
                "new_chunks_stored": 0
            }

    except Exception as e:
        logger.error(f"Error during document indexing: {e}")
        raise HTTPException(status_code=500, detail=f"Error during document indexing: {str(e)}")