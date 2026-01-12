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

@router.post("/query", summary="Query the textbook knowledge base")
async def query_textbook(user_query: UserQuery):
    """
    Accepts user questions, embeds them using the configured embedding provider (Cohere by default),
    performs semantic search in Qdrant to find relevant textbook chunks, sends chunks to agent,
    and returns responses. If no matching content is found, system responds with
    "This answer is not available in the textbook."
    """
    try:
        # Initialize services
        qdrant_service = QdrantService()
        embedding_service = UnifiedEmbeddingService()  # Use the unified service that defaults to Cohere
        rag_agent = RAGAgent()

        # Create embedding for the query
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
        logger.error(f"Error during query processing: {e}")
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
            raise HTTPException(status_code=500, detail=f"Error during query processing: {str(e)}")

@router.get("/documents", summary="Get list of all documents in the knowledge base")
async def get_documents():
    """
    Returns a list of all unique document names stored in the vector database.
    """
    try:
        qdrant_service = QdrantService()

        documents = qdrant_service.get_all_documents()

        return {
            "documents": documents,
            "count": len(documents)
        }
    except Exception as e:
        logger.error(f"Error retrieving documents: {e}")
        raise HTTPException(status_code=500, detail=f"Error retrieving documents: {str(e)}")