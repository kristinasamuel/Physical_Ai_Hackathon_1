import logging
from typing import List
from ..models.chunk import DocumentChunk
from ..services.unified_embedding_service import UnifiedEmbeddingService
from ..services.qdrant_service import QdrantService
from ..config.settings import settings
from google.generativeai import GenerativeModel
import google.generativeai as genai
import hashlib
import time
from functools import wraps

logger = logging.getLogger(__name__)

class SimpleRAGAgent:
    """
    Single RAG Agent that generates responses based ONLY on textbook content using Cohere embeddings
    Uses Cohere embeddings for retrieval and Gemini for text generation, ensuring all responses
    are based strictly on the textbook content.
    """
    def __init__(self):
        # Initialize the unified embedding service that defaults to Cohere
        self.embedding_service = UnifiedEmbeddingService()
        self.qdrant_service = QdrantService()

        # Configure the Gemini API for text generation
        genai.configure(api_key=settings.gemini_api_key)
        self.model = genai.GenerativeModel(
            model_name='gemini-1.5-flash',  # Using a valid and available model
            system_instruction=self._get_system_instruction()
        )

        # Initialize cache for responses (query hash -> (response, timestamp))
        self._response_cache = {}
        self._cache_ttl_seconds = 300  # 5 minutes TTL

    def _get_cache_key(self, query: str) -> str:
        """
        Generate a cache key for the given query
        """
        return hashlib.md5(query.encode()).hexdigest()

    def _get_cached_response(self, query: str) -> str:
        """
        Get cached response if available and not expired
        """
        cache_key = self._get_cache_key(query)
        if cache_key in self._response_cache:
            response, timestamp = self._response_cache[cache_key]
            if time.time() - timestamp < self._cache_ttl_seconds:
                logger.info(f"Cache hit for query: {query[:30]}...")
                return response
            else:
                # Remove expired cache entry
                del self._response_cache[cache_key]
        return None

    def _set_cached_response(self, query: str, response: str):
        """
        Cache the response for the given query
        """
        cache_key = self._get_cache_key(query)
        self._response_cache[cache_key] = (response, time.time())
        logger.info(f"Cache set for query: {query[:30]}...")

    def _cleanup_expired_cache(self):
        """
        Remove expired cache entries to prevent memory issues
        """
        current_time = time.time()
        expired_keys = [
            key for key, (_, timestamp) in self._response_cache.items()
            if current_time - timestamp >= self._cache_ttl_seconds
        ]
        for key in expired_keys:
            del self._response_cache[key]
        if expired_keys:
            logger.info(f"Cleaned up {len(expired_keys)} expired cache entries")

    def _get_system_instruction(self) -> str:
        """
        Get the system instruction for the single RAG agent
        """
        return (
            "You are the Textbook Expert Assistant. Your role is to answer questions based ONLY on the provided textbook content. "
            "If the answer is not available in the provided context, respond with: 'This answer is not available in the textbook.' "
            "Always be accurate, concise, and cite information from the textbook content when possible. "
            "Do not make up information or go beyond what is provided in the context. "
            "Ensure you always provide a response to the user's query."
        )

    def generate_response(self, query: str) -> str:
        """
        Handle all queries using the single RAG agent with textbook content
        Uses Cohere embeddings to search for relevant content in Qdrant and generates responses
        based strictly on the textbook content.
        """
        try:
            # Check if response is already cached
            cached_response = self._get_cached_response(query)
            if cached_response:
                return cached_response

            logger.info(f"Processing query with RAG agent: {query[:50]}...")

            # Create embedding for the query using Cohere embedding service
            query_embedding = self.embedding_service.create_query_embedding(query)

            # Search for relevant chunks in Qdrant
            relevant_chunks = self.qdrant_service.search_chunks(query_embedding, top_k=3)  # Using top 3 for better performance

            if not relevant_chunks:
                # No matching content found in textbook
                response = "This answer is not available in the textbook."
            else:
                # Combine the relevant chunks into a context string (limiting context length for faster processing)
                context_parts = []
                total_chars = 0
                max_chars = 3000  # Limit context length for faster processing

                for chunk in relevant_chunks:
                    chunk_text = f"Document: {chunk.doc_name}\nContent: {chunk.chunk_text}"
                    if total_chars + len(chunk_text) > max_chars:
                        break
                    context_parts.append(chunk_text)
                    total_chars += len(chunk_text)

                context = "\n\n".join(context_parts)

                # Create the prompt with context
                prompt = f"""
                Context: {context}

                Question: {query}

                Please provide an answer based on the context provided above. If the answer is not available in the context, respond with: 'This answer is not available in the textbook.'
                Be thorough but concise in your response based on the textbook content.
                """

                # Generate content using the model
                response = self.model.generate_content(prompt)

                # Return the text of the response, handling potential None values
                if hasattr(response, 'text') and response.text:
                    response = response.text
                else:
                    # If response.text is not available, try to get it from candidates
                    if hasattr(response, 'candidates') and response.candidates:
                        candidate = response.candidates[0]
                        if hasattr(candidate, 'content') and hasattr(candidate.content, 'parts') and candidate.content.parts:
                            response = str(candidate.content.parts[0].text)
                    else:
                        response = "This answer is not available in the textbook."

            # Cache the response for future use
            self._set_cached_response(query, response)
            return response

        except Exception as e:
            logger.error(f"Error in RAG agent: {e}")
            # Always return a response to ensure the agent always responds
            error_response = "This answer is not available in the textbook."
            self._set_cached_response(query, error_response)
            return error_response