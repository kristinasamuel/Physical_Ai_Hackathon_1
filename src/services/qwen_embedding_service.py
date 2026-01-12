from typing import List
import logging
import hashlib
from ..config.settings import settings

logger = logging.getLogger(__name__)

class QwenEmbeddingService:
    """
    Service class for handling text embeddings using Qwen model
    For now, using a simulated approach since the actual Qwen model requires large dependencies
    """
    def __init__(self):
        # In a real implementation, we would load the Qwen model here
        # For now, we'll just log that we're using the mock service
        logger.info("Initializing Qwen Embedding Service (mock implementation)")
        self.model_name = settings.qwen_embedding_model

    def create_embedding(self, text: str) -> List[float]:
        """
        Create a single embedding for the given text using Qwen
        This is a mock implementation that generates embeddings based on text hash
        """
        try:
            # Create a more sophisticated mock embedding based on the text content
            import hashlib
            import math

            # Create a hash of the text
            text_hash = hashlib.sha256(text.encode()).hexdigest()

            # Convert hex to float values with a more complex algorithm
            embedding = []
            for i in range(0, len(text_hash), 2):
                hex_pair = text_hash[i:i+2]
                val = int(hex_pair, 16) / 255.0  # Normalize to 0-1
                # Apply a sine transformation to make it more "vector-like"
                transformed_val = math.sin(val * math.pi) * 0.5 + 0.5
                embedding.append(transformed_val)

            # Pad or truncate to a fixed size (using 384 dimensions which is common for embedding models)
            target_size = 384
            while len(embedding) < target_size:
                embedding.append(0.0)
            embedding = embedding[:target_size]

            return embedding
        except Exception as e:
            logger.error(f"Error creating Qwen embedding: {e}")
            # Fallback to simple embedding
            text_hash = hashlib.md5(text.encode()).hexdigest()
            embedding = []
            for i in range(0, len(text_hash), 2):
                hex_pair = text_hash[i:i+2]
                val = int(hex_pair, 16) / 255.0
                embedding.append(val)
            while len(embedding) < 384:
                embedding.append(0.0)
            embedding = embedding[:384]
            return embedding

    def create_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Create embeddings for a list of texts using Qwen
        """
        try:
            embeddings = []
            for text in texts:
                embedding = self.create_embedding(text)
                embeddings.append(embedding)
            return embeddings
        except Exception as e:
            logger.error(f"Error creating Qwen embeddings: {e}")
            raise

    def create_query_embedding(self, query: str) -> List[float]:
        """
        Create an embedding for a query (optimized for retrieval) using Qwen
        """
        return self.create_embedding(query)