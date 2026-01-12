from qdrant_client import QdrantClient
from qdrant_client.http import models
from typing import List, Optional
from ..models.chunk import DocumentChunk
from ..config.settings import settings
import logging

logger = logging.getLogger(__name__)

class QdrantService:
    """
    Service class for handling Qdrant vector database operations
    """
    def __init__(self):
        # Initialize Qdrant client
        if settings.qdrant_api_key:
            self.client = QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key,
                prefer_grpc=False  # Using HTTP instead of gRPC
            )
        else:
            # For local Qdrant instances without authentication
            self.client = QdrantClient(host='localhost', port=6333)

        self.collection_name = settings.qdrant_collection_name
        self._ensure_collection_exists()

    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """
        Calculate cosine similarity between two vectors
        """
        import math

        # Calculate dot product
        dot_product = sum(a * b for a, b in zip(vec1, vec2))

        # Calculate magnitudes
        magnitude1 = math.sqrt(sum(a * a for a in vec1))
        magnitude2 = math.sqrt(sum(a * a for a in vec2))

        # Avoid division by zero
        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0

        # Calculate cosine similarity
        return dot_product / (magnitude1 * magnitude2)

    def _get_vector_size(self) -> int:
        """
        Get the appropriate vector size based on the configured embedding provider
        """
        from ..config.settings import settings

        embedding_provider = getattr(settings, 'embedding_provider', 'cohere').lower()

        if embedding_provider == 'qwen':
            # Qwen embedding service uses 384-dimensional vectors
            return 384
        elif embedding_provider == 'gemini':
            # Gemini embedding models typically use 768 or 1024 dimensions
            # Using 1024 as a safe default
            return 1024
        else:
            # Default to 1024 for Cohere and other providers
            return 1024

    def _ensure_collection_exists(self):
        """
        Ensure the collection exists with proper configuration
        """
        try:
            # Check if collection exists
            collections = self.client.get_collections()
            collection_exists = any(col.name == self.collection_name for col in collections.collections)

            if not collection_exists:
                # Create collection with appropriate vector size based on embedding provider
                vector_size = self._get_vector_size()
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=vector_size,
                        distance=models.Distance.COSINE
                    )
                )
                logger.info(f"Created Qdrant collection: {self.collection_name} with {vector_size} dimensions")
            else:
                logger.info(f"Qdrant collection already exists: {self.collection_name}")

                # Verify the collection has the correct vector size
                collection_info = self.client.get_collection(self.collection_name)
                current_size = collection_info.config.params.vectors.size
                expected_size = self._get_vector_size()

                if current_size != expected_size:
                    logger.warning(f"Collection has {current_size} dimensions but expected {expected_size}. "
                                 f"Consider recreating the collection for the new embedding provider.")

        except Exception as e:
            # Check if it's a timeout or network error
            error_msg = str(e).lower()
            if ("timeout" in error_msg or "timed out" in error_msg or
                "connection" in error_msg or "read" in error_msg or
                "network" in error_msg or "connect" in error_msg):
                logger.warning(f"Network error when checking collection existence: {e}")
                # Just log the warning but don't raise - assume collection exists and continue
                logger.info(f"Assuming collection {self.collection_name} exists and continuing...")
            else:
                logger.error(f"Error ensuring collection exists: {e}")
                raise

    def store_chunks(self, chunks: List[DocumentChunk]) -> bool:
        """
        Store document chunks in Qdrant
        """
        try:
            points = []
            for chunk in chunks:
                if chunk.embedding is None:
                    logger.warning(f"Chunk {chunk.chunk_id} has no embedding, skipping")
                    continue

                point = models.PointStruct(
                    id=chunk.chunk_id,
                    vector=chunk.embedding,
                    payload={
                        "chunk_text": chunk.chunk_text,
                        "doc_name": chunk.doc_name,
                        "metadata": chunk.metadata
                    }
                )
                points.append(point)

            if points:
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points
                )
                logger.info(f"Stored {len(points)} chunks in Qdrant collection {self.collection_name}")
                return True

            return False
        except Exception as e:
            logger.error(f"Error storing chunks in Qdrant: {e}")
            raise

    def search_chunks(self, query_embedding: List[float], top_k: int = 5) -> List[DocumentChunk]:
        """
        Search for relevant chunks based on query embedding
        """
        # For cloud-hosted Qdrant, we'll use the scroll method with enhanced semantic similarity
        # since the standard search method is not available
        logger.info("Using scroll with enhanced semantic similarity calculation...")

        try:
            # Get all chunks from the collection
            scroll_result, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=10000,  # Reasonable limit to avoid timeouts
                with_payload=True,
                with_vectors=True  # Include vectors for similarity calculation
            )

            # Calculate cosine similarity between query embedding and each chunk's embedding
            chunk_similarities = []
            for point in scroll_result:
                if point.vector is not None:  # Only process chunks that have embeddings
                    try:
                        # Calculate cosine similarity
                        similarity = self._cosine_similarity(query_embedding, point.vector)

                        # Include ALL chunks with their similarity scores, don't filter
                        # This ensures we have content to work with even if similarity is low
                        chunk = DocumentChunk(
                            chunk_id=str(point.id),
                            chunk_text=point.payload["chunk_text"],
                            doc_name=point.payload["doc_name"],
                            embedding=None,  # Don't include embedding in response to save memory
                            metadata=point.payload.get("metadata", {})
                        )
                        chunk_similarities.append((chunk, similarity))
                    except Exception as calc_error:
                        logger.warning(f"Error calculating similarity for chunk {point.id}: {calc_error}")
                        # Still include the chunk with 0 similarity if calculation fails, to not lose content
                        chunk = DocumentChunk(
                            chunk_id=str(point.id),
                            chunk_text=point.payload["chunk_text"],
                            doc_name=point.payload["doc_name"],
                            embedding=None,
                            metadata=point.payload.get("metadata", {})
                        )
                        chunk_similarities.append((chunk, 0.0))  # Zero similarity as fallback

            # Sort by similarity score (descending) and return top_k
            chunk_similarities.sort(key=lambda x: x[1], reverse=True)

            # Always return top_k chunks regardless of similarity scores
            # This ensures the LLM always has content to work with
            top_chunks = [chunk for chunk, similarity in chunk_similarities[:top_k]]

            # If we don't have enough chunks, pad with additional ones
            if len(top_chunks) < top_k:
                additional_chunks = []
                existing_ids = {chunk.chunk_id for chunk in top_chunks}
                for point in scroll_result:
                    if len(top_chunks) + len(additional_chunks) >= top_k:
                        break
                    if point.vector is not None and str(point.id) not in existing_ids:
                        chunk = DocumentChunk(
                            chunk_id=str(point.id),
                            chunk_text=point.payload["chunk_text"],
                            doc_name=point.payload["doc_name"],
                            embedding=None,
                            metadata=point.payload.get("metadata", {})
                        )
                        additional_chunks.append(chunk)

                top_chunks.extend(additional_chunks)

            logger.info(f"Found {len(top_chunks)} most similar chunks using cosine similarity calculation")
            return top_chunks

        except Exception as e:
            logger.error(f"Error during search operation: {e}")
            logger.error(f"Error type: {type(e).__name__}")

            # If the main approach fails, try a simple scroll without similarity calculation
            try:
                logger.info("Falling back to simple scroll method...")
                scroll_result, next_offset = self.client.scroll(
                    collection_name=self.collection_name,
                    limit=top_k,
                    with_payload=True
                )

                chunks = []
                for point in scroll_result:
                    chunk = DocumentChunk(
                        chunk_id=str(point.id),
                        chunk_text=point.payload["chunk_text"],
                        doc_name=point.payload["doc_name"],
                        embedding=None,
                        metadata=point.payload.get("metadata", {})
                    )
                    chunks.append(chunk)

                logger.info(f"Retrieved {len(chunks)} chunks using simple scroll fallback")
                return chunks
            except Exception as fallback_error:
                logger.error(f"Simple scroll fallback also failed: {fallback_error}")
                return []  # Return empty list if all methods fail

    def check_chunk_exists(self, chunk_text: str) -> bool:
        """
        Check if a chunk with the same text already exists in the database
        This helps implement idempotent behavior for ingestion
        """
        try:
            # Use scroll API to find chunks with matching text
            scroll_result, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="payload.chunk_text",
                            match=models.MatchText(text=chunk_text[:100])  # Match first 100 chars
                        )
                    ]
                ),
                limit=1
            )
            return len(scroll_result) > 0
        except Exception as e:
            logger.error(f"Error checking if chunk exists: {e}")
            return False

    def get_all_documents(self) -> List[str]:
        """
        Get all unique document names stored in the collection
        """
        try:
            # Get all unique doc_name values from the collection
            distinct_result = self.client.scroll(
                collection_name=self.collection_name,
                limit=10000,  # Adjust based on expected max number of chunks
                with_payload=True
            )

            doc_names = set()
            for point in distinct_result[0]:
                if "doc_name" in point.payload:
                    doc_names.add(point.payload["doc_name"])

            return list(doc_names)
        except Exception as e:
            logger.error(f"Error getting all documents: {e}")
            return []