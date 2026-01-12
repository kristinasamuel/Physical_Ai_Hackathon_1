from typing import List
import cohere
import logging
from ..config.settings import settings
from .embedding_interface import EmbeddingServiceInterface

logger = logging.getLogger(__name__)

class CohereEmbeddingService(EmbeddingServiceInterface):
    """
    Service class for handling text embeddings using Cohere API
    """
    def __init__(self):
        # Validate that the Cohere API key is provided
        if not settings.cohere_api_key or settings.cohere_api_key.strip() == "":
            raise ValueError("COHERE_API_KEY environment variable is not set. Please configure your Cohere API key.")

        # Initialize the Cohere client with the provided API key
        self.client = cohere.Client(api_key=settings.cohere_api_key)
        # Use the English embedding model as specified
        self.model_name = "embed-english-v3.0"  # Updated to use the correct Cohere model

    def create_embedding(self, text: str) -> List[float]:
        """
        Create a single embedding for the given text
        """
        try:
            response = self.client.embed(
                texts=[text],
                model=self.model_name,
                input_type="search_document"  # Optimize for document retrieval
            )
            # Return the first embedding (we only sent one text)
            return response.embeddings[0]
        except Exception as e:
            logger.error(f"Error creating Cohere embedding: {e}")
            # Check if it's a quota limit error
            error_str = str(e)
            error_msg = error_str.lower()
            if "quota" in error_msg or "rate limit" in error_msg or "429" in error_msg or "billing" in error_msg or "api key" in error_msg:
                logger.error("Cohere API quota limit or billing issue. Please check your API key usage or billing setup.")
                raise Exception("API quota limit or billing issue. Please set up billing for your Cohere account to continue using the API.")
            raise

    def create_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Create embeddings for a list of texts
        """
        try:
            response = self.client.embed(
                texts=texts,
                model=self.model_name,
                input_type="search_document"  # Optimize for document retrieval
            )
            return response.embeddings
        except Exception as e:
            logger.error(f"Error creating Cohere embeddings: {e}")
            raise

    def create_query_embedding(self, query: str) -> List[float]:
        """
        Create an embedding for a query (optimized for retrieval)
        """
        try:
            response = self.client.embed(
                texts=[query],
                model=self.model_name,
                input_type="search_query"  # Optimize for query retrieval
            )
            # Return the first embedding (we only sent one query)
            return response.embeddings[0]
        except Exception as e:
            logger.error(f"Error creating Cohere query embedding: {e}")
            # Check if it's a quota limit error
            error_str = str(e)
            error_msg = error_str.lower()
            if "quota" in error_msg or "rate limit" in error_msg or "429" in error_msg or "billing" in error_msg or "api key" in error_msg:
                logger.error("Cohere API quota limit or billing issue. Please check your API key usage or billing setup.")
                raise Exception("API quota limit or billing issue. Please set up billing for your Cohere account to continue using the API.")
            raise