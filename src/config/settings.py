from pydantic_settings import BaseSettings
from typing import Optional
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Settings(BaseSettings):
    # API Keys and URLs
    openrouter_api_key: str = os.getenv("OPENROUTER_API_KEY", "")  # OpenRouter API key
    openrouter_model: str = os.getenv("OPENROUTER_MODEL", "mistralai/devstral-2512:free")  # OpenRouter model
    openrouter_base_url: str = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")  # OpenRouter base URL
    cohere_api_key: str = os.getenv("COHERE_API_KEY", "")  # Cohere API key
    qdrant_url: str = os.getenv("QDRANT_URL", "")
    qdrant_api_key: str = os.getenv("QDRANT_API_KEY", "")

    # Document path
    book_docs_path: str = os.getenv("BOOK_DOCS_PATH", "./docs")

    # Qdrant settings
    qdrant_collection_name: str = "textbook_vectors"

    # Embedding settings
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "cohere")  # Default to Cohere
    embedding_model: str = "text-embedding-004"  # Updated Gemini embedding model
    cohere_embedding_model: str = os.getenv("COHERE_EMBEDDING_MODEL", "embed-multilingual-v3.0")  # Cohere embedding model
    qwen_embedding_model: str = os.getenv("QWEN_EMBEDDING_MODEL", "Qwen/Qwen2.5-7B-Instruct-Embedding")  # Qwen model for embeddings
    chunk_size: int = 1000  # Size of text chunks for embedding
    chunk_overlap: int = 200  # Overlap between chunks

    # Query settings
    top_k: int = 5  # Number of top chunks to retrieve

    # Application settings
    app_host: str = os.getenv("APP_HOST", "0.0.0.0")
    app_port: int = int(os.getenv("APP_PORT", "8001"))

    class Config:
        env_file = ".env"

settings = Settings()