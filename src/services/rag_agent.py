from typing import List
from ..models.chunk import DocumentChunk
from ..services.openrouter_service import OpenRouterService
from ..config.settings import settings
import logging

logger = logging.getLogger(__name__)

class RAGAgent:
    """
    ChatKit-Python Agent that generates responses based on retrieved document chunks using OpenRouter
    """
    def __init__(self):
        # Initialize the OpenRouter service for text generation
        self.llm_service = OpenRouterService()

    def generate_response(self, query: str, relevant_chunks: List[DocumentChunk]) -> str:
        """
        Generate a response based on the query and relevant chunks using OpenRouter
        """
        try:
            # Combine the relevant chunks into a context string
            context = "\n\n".join([f"Document: {chunk.doc_name}\nContent: {chunk.chunk_text}" for chunk in relevant_chunks])

            # Generate response using OpenRouter
            response = self.llm_service.generate_response(query, context)

            return response

        except Exception as e:
            logger.error(f"Error generating response: {e}")
            import traceback
            traceback.print_exc()
            return "This answer is not available in the textbook."