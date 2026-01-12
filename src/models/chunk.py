from pydantic import BaseModel
from typing import List, Dict, Optional
from uuid import uuid4
from datetime import datetime

class DocumentChunk(BaseModel):
    """
    Represents a chunk of text from the textbook documents that has been processed and vectorized for storage in the vector database.
    """
    chunk_id: str
    chunk_text: str
    doc_name: str
    embedding: Optional[List[float]] = None
    metadata: Optional[Dict] = {}

    class Config:
        # Allow additional fields if needed in the future
        extra = "allow"

    @classmethod
    def create_chunk(cls, chunk_text: str, doc_name: str, embedding: Optional[List[float]] = None, metadata: Optional[Dict] = None):
        """
        Create a new DocumentChunk with a generated chunk_id
        """
        chunk_id = str(uuid4())
        return cls(
            chunk_id=chunk_id,
            chunk_text=chunk_text,
            doc_name=doc_name,
            embedding=embedding,
            metadata=metadata or {}
        )