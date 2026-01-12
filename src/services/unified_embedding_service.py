from typing import List
from .embedding_interface import EmbeddingServiceInterface
from .cohere_embedding_service import CohereEmbeddingService
from .embedding_service import EmbeddingService
from .qwen_embedding_service import QwenEmbeddingService
from ..config.settings import settings
import logging

logger = logging.getLogger(__name__)

class EmbeddingServiceFactory:
    """
    Factory class to create the appropriate embedding service based on configuration
    """
    @staticmethod
    def create_embedding_service() -> EmbeddingServiceInterface:
        """
        Create an embedding service based on the configuration.
        Currently configured to use Cohere as the primary embedding service.
        Falls back to Gemini if Cohere is not properly configured.
        """
        embedding_provider = settings.embedding_provider.lower() if hasattr(settings, 'embedding_provider') else 'cohere'

        if embedding_provider == 'cohere':
            logger.info("Attempting to use Cohere embedding service")
            try:
                # Try to initialize Cohere service
                cohere_service = CohereEmbeddingService()
                logger.info("Successfully initialized Cohere embedding service")
                return cohere_service
            except ValueError as e:
                logger.warning(f"Cohere embedding service failed to initialize: {e}")
                logger.info("Falling back to Gemini embedding service")
                # Fall back to Gemini if Cohere fails
                return EmbeddingService()
        elif embedding_provider == 'gemini':
            logger.info("Using Gemini embedding service")
            return EmbeddingService()
        elif embedding_provider == 'qwen':
            logger.info("Using Qwen embedding service")
            return QwenEmbeddingService()
        else:
            # Default to Cohere with fallback
            logger.info("Attempting to use Cohere embedding service (default)")
            try:
                # Try to initialize Cohere service
                cohere_service = CohereEmbeddingService()
                logger.info("Successfully initialized Cohere embedding service")
                return cohere_service
            except ValueError as e:
                logger.warning(f"Cohere embedding service failed to initialize: {e}")
                logger.info("Falling back to Gemini embedding service")
                # Fall back to Gemini if Cohere fails
                return EmbeddingService()

# For backward compatibility and to make the transition easier, we'll create a unified service
class UnifiedEmbeddingService(EmbeddingServiceInterface):
    """
    Unified embedding service that uses the configured provider (Cohere by default)
    """
    def __init__(self):
        self.service = EmbeddingServiceFactory.create_embedding_service()

    def create_embedding(self, text: str) -> List[float]:
        """
        Create a single embedding for the given text
        """
        return self.service.create_embedding(text)

    def create_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Create embeddings for a list of texts
        """
        return self.service.create_embeddings(texts)

    def create_query_embedding(self, query: str) -> List[float]:
        """
        Create an embedding for a query (optimized for retrieval)
        """
        return self.service.create_query_embedding(query)