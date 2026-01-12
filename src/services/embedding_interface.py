from abc import ABC, abstractmethod
from typing import List

class EmbeddingServiceInterface(ABC):
    """
    Abstract interface for embedding services
    """

    @abstractmethod
    def create_embedding(self, text: str) -> List[float]:
        """
        Create a single embedding for the given text
        """
        pass

    @abstractmethod
    def create_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Create embeddings for a list of texts
        """
        pass

    @abstractmethod
    def create_query_embedding(self, query: str) -> List[float]:
        """
        Create an embedding for a query (optimized for retrieval)
        """
        pass