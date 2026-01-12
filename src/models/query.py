from pydantic import BaseModel
from typing import List, Optional
from uuid import uuid4
from datetime import datetime
from .chunk import DocumentChunk

class UserQuery(BaseModel):
    """
    Represents a question or query submitted by a user to the RAG system.
    """
    query_id: str
    query_text: str
    query_embedding: Optional[List[float]] = None
    timestamp: datetime = datetime.now()
    retrieved_chunks: Optional[List[DocumentChunk]] = []
    top_k: int = 5

    class Config:
        # Allow additional fields if needed in the future
        extra = "allow"

    @classmethod
    def create_query(cls, query_text: str, top_k: int = 5):
        """
        Create a new UserQuery with a generated query_id
        """
        query_id = str(uuid4())
        return cls(
            query_id=query_id,
            query_text=query_text,
            top_k=top_k
        )