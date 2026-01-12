from typing import List
import google.generativeai as genai
from ..config.settings import settings
import logging

logger = logging.getLogger(__name__)

class EmbeddingService:
    """
    Service class for handling text embeddings using Google's Gemini API
    """
    def __init__(self):
        # Configure the Gemini API with the provided key
        genai.configure(api_key=settings.gemini_api_key)
        # Store the model name for use with embed_content
        self.model_name = settings.embedding_model

    def create_embedding(self, text: str) -> List[float]:
        """
        Create a single embedding for the given text
        """
        try:
            response = genai.embed_content(
                model=self.model_name,
                content=[text],
                task_type="RETRIEVAL_DOCUMENT"  # Optimize for document retrieval
            )
            # Return the first embedding (we only sent one text)
            return response['embedding'][0]
        except Exception as e:
            logger.error(f"Error creating embedding: {e}")
            # Check if it's a quota limit error
            error_str = str(e)
            error_msg = error_str.lower()
            if "quota" in error_msg or "rate limit" in error_msg or "429" in error_msg or "billing" in error_msg:
                logger.error("Gemini API quota limit or billing issue. Please check your API key usage or billing setup.")
                raise Exception("API quota limit or billing issue. Please set up billing for your Google Cloud project to continue using the API.")
            raise

    def create_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Create embeddings for a list of texts
        """
        try:
            response = genai.embed_content(
                model=self.model_name,
                content=texts,
                task_type="RETRIEVAL_DOCUMENT"  # Optimize for document retrieval
            )
            return response['embedding']
        except Exception as e:
            logger.error(f"Error creating embeddings: {e}")
            raise

    def create_query_embedding(self, query: str) -> List[float]:
        """
        Create an embedding for a query (optimized for retrieval)
        """
        try:
            response = genai.embed_content(
                model=self.model_name,
                content=[query],
                task_type="RETRIEVAL_QUERY"  # Optimize for query retrieval
            )
            # Return the first embedding (we only sent one query)
            return response['embedding'][0]
        except Exception as e:
            logger.error(f"Error creating query embedding: {e}")
            # Check if it's a quota limit error
            error_str = str(e)
            error_msg = error_str.lower()
            if "quota" in error_msg or "rate limit" in error_msg or "429" in error_msg or "billing" in error_msg:
                logger.error("Gemini API quota limit or billing issue. Please check your API key usage or billing setup.")
                raise Exception("API quota limit or billing issue. Please set up billing for your Google Cloud project to continue using the API.")
            raise