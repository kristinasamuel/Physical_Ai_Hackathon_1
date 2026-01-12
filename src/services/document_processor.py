import os
import logging
from typing import List
from pathlib import Path
import re
from ..models.chunk import DocumentChunk
from ..services.unified_embedding_service import UnifiedEmbeddingService
from ..config.settings import settings

logger = logging.getLogger(__name__)

class DocumentProcessor:
    """
    Service class for processing documents - reading, parsing, and chunking
    """
    def __init__(self, embedding_service: UnifiedEmbeddingService):
        self.embedding_service = embedding_service

    def read_documents_from_path(self, path: str = None) -> List[str]:
        """
        Read all .md and .mdx files from the specified path and return their content as a list of strings
        """
        if path is None:
            path = settings.book_docs_path

        documents = []
        path_obj = Path(path)

        # Find all markdown and mdx files in the directory and subdirectories
        md_files = path_obj.rglob("*.md")
        mdx_files = path_obj.rglob("*.mdx")

        # Combine both file types
        all_files = list(md_files) + list(mdx_files)

        for file_path in all_files:
            try:
                with open(file_path, 'r', encoding='utf-8') as file:
                    content = file.read()
                    documents.append(content)
                    logger.info(f"Read document: {file_path}")
            except Exception as e:
                logger.error(f"Error reading file {file_path}: {e}")

        return documents

    def convert_md_to_text(self, md_content: str) -> str:
        """
        Convert markdown/MDX content to plain text by removing markdown formatting
        """
        # Remove frontmatter (YAML metadata at the beginning of files)
        text = re.sub(r'^---\n.*?\n---\n', '', md_content, flags=re.DOTALL)

        # Remove JSX-style imports and components (common in MDX)
        text = re.sub(r'^import.*?from.*?;?\n', '', text, flags=re.MULTILINE)
        text = re.sub(r'^export.*?;?\n', '', text, flags=re.MULTILINE)

        # Remove markdown/MDX headers
        text = re.sub(r'^#+\s*', '', text, flags=re.MULTILINE)

        # Remove bold and italic formatting
        text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
        text = re.sub(r'\*(.*?)\*', r'\1', text)
        text = re.sub(r'__(.*?)__', r'\1', text)
        text = re.sub(r'_(.*?)_', r'\1', text)

        # Remove links and images - make sure capture groups exist before referencing them
        text = re.sub(r'!\[.*?\]\(.*?\)', '', text)
        # For links, make sure we have content in the first group before referencing it
        text = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', text)  # [text](url) -> text

        # Remove MDX component tags (e.g., <ComponentName>...</ComponentName>)
        text = re.sub(r'<[^>]*>', '', text)

        # Remove code blocks - handle both fenced and inline cases carefully
        # First, handle standard fenced code blocks
        text = re.sub(r'```.*?\n(.*?)```', r'\1', text, flags=re.DOTALL)
        # Then remove any remaining backticks that might cause issues
        text = re.sub(r'```.*$', '', text, flags=re.DOTALL)  # Remove unclosed code blocks from ```

        # Remove inline code
        text = re.sub(r'`(.*?)`', r'\1', text)

        # Remove horizontal rules
        text = re.sub(r'^---+$', '', text, flags=re.MULTILINE)

        # Remove extra whitespace and normalize
        text = re.sub(r'\n\s*\n', '\n\n', text)
        text = text.strip()

        return text

    def chunk_text(self, text: str, chunk_size: int = None, chunk_overlap: int = None) -> List[str]:
        """
        Split text into chunks of specified size with overlap
        """
        if chunk_size is None:
            chunk_size = settings.chunk_size
        if chunk_overlap is None:
            chunk_overlap = settings.chunk_overlap

        chunks = []
        start = 0

        while start < len(text):
            # Calculate end position
            end = start + chunk_size

            # If we're near the end, just take the remaining text
            if end >= len(text):
                chunk = text[start:]
            else:
                # Try to break at sentence boundary if possible
                chunk = text[start:end]

                # Find the last sentence boundary within the chunk
                last_sentence = max(
                    chunk.rfind('. '),
                    chunk.rfind('? '),
                    chunk.rfind('! '),
                    chunk.rfind('\n')
                )

                # Adjust the position relative to the original text
                if last_sentence != -1:
                    last_sentence = start + last_sentence

                if last_sentence > start and last_sentence < end:
                    # Break at sentence boundary
                    chunk = text[start:last_sentence + 1]
                    end = last_sentence + 1
                else:
                    # Just break at the chunk size
                    chunk = text[start:end]

            chunks.append(chunk.strip())

            # Move start position by chunk size minus overlap
            start = end - chunk_overlap if end < len(text) else len(text)

        # Filter out empty chunks
        chunks = [chunk for chunk in chunks if chunk.strip()]

        return chunks

    def process_document(self, doc_content: str, doc_name: str) -> List[DocumentChunk]:
        """
        Process a single document: convert to text, chunk, and create embeddings
        """
        # Convert markdown to plain text
        plain_text = self.convert_md_to_text(doc_content)

        # Split into chunks
        text_chunks = self.chunk_text(plain_text)

        # Create DocumentChunk objects with embeddings
        document_chunks = []
        for chunk_text in text_chunks:
            # Create embedding for the chunk
            embedding = self.embedding_service.create_embedding(chunk_text)

            # Create DocumentChunk object
            chunk = DocumentChunk.create_chunk(
                chunk_text=chunk_text,
                doc_name=doc_name,
                embedding=embedding
            )

            document_chunks.append(chunk)

        return document_chunks

    def process_all_documents(self) -> List[DocumentChunk]:
        """
        Process all documents from the configured path
        """
        logger.info(f"Starting to process documents from path: {settings.book_docs_path}")

        # Read all documents
        documents = self.read_documents_from_path()

        all_chunks = []

        for i, doc_content in enumerate(documents):
            # Use a simple name for the document (e.g., doc_0.md, doc_1.md, etc.)
            doc_name = f"doc_{i}.md"

            logger.info(f"Processing document: {doc_name}")

            # Process the document
            chunks = self.process_document(doc_content, doc_name)

            # Add to the list of all chunks
            all_chunks.extend(chunks)

            logger.info(f"Processed {len(chunks)} chunks from {doc_name}")

        logger.info(f"Total processed chunks: {len(all_chunks)}")

        return all_chunks