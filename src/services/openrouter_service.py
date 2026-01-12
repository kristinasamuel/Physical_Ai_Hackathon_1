from typing import List, Dict, Any
import openai
import os
import logging
from ..config.settings import settings

logger = logging.getLogger(__name__)

class OpenRouterService:
    """
    Service class for handling text generation using OpenRouter API
    """
    def __init__(self):
        # Validate that the OpenRouter API key is provided
        if not settings.openrouter_api_key or settings.openrouter_api_key.strip() == "":
            raise ValueError("OPENROUTER_API_KEY environment variable is not set. Please configure your OpenRouter API key.")

        # Store settings but don't initialize client until needed
        self.base_url = settings.openrouter_base_url
        self.api_key = settings.openrouter_api_key
        self.model_name = settings.openrouter_model  # Use model from settings

    def _get_client(self):
        """Create a fresh client instance to avoid connection reuse issues."""
        return openai.OpenAI(
            base_url=self.base_url,
            api_key=self.api_key
        )

    def generate_response(self, prompt: str, context: str = "") -> str:
        """
        Generate a response using the OpenRouter model
        """
        try:
            # Build the full prompt with context - provide more detailed instructions
            full_prompt = f"""Context:
{context}

Question: {prompt}

Please analyze the context carefully and provide the most relevant information related to the question. Even if the exact question isn't answered directly in the context, look for related concepts, definitions, or information that addresses the topic. Prioritize sharing relevant information over saying 'not available'. If you cannot find any relevant information at all, then respond with: 'This answer is not available in the textbook.'"""

            # Get a fresh client instance to avoid connection reuse issues
            client = self._get_client()

            response = client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {
                        "role": "system",
                        "content": """You are an expert textbook assistant. Your primary goal is to extract and present relevant information from the provided textbook content. Follow these guidelines:

1. Carefully analyze ALL provided context for ANY information related to the question
2. Even if the exact question isn't directly answered, look for related concepts, examples, or explanations that address the topic
3. Prioritize sharing relevant information over saying 'not available'
4. If multiple pieces of information are relevant, synthesize them into a coherent response
5. Only respond with 'This answer is not available in the textbook' if NO relevant information exists at all
6. NEVER fabricate information or hallucinate
7. Be comprehensive but focused on the question
8. Structure your response clearly with relevant details from the text"""
                    },
                    {
                        "role": "user",
                        "content": full_prompt
                    }
                ],
                temperature=0.1,  # Low temperature for more consistent, factual responses
                max_tokens=800  # Increased token limit for more comprehensive responses
            )

            return response.choices[0].message.content.strip()

        except Exception as e:
            logger.error(f"Error generating response from OpenRouter: {e}")
            raise

    def health_check(self) -> bool:
        """
        Check if the OpenRouter service is accessible
        """
        try:
            # Test with a simple prompt
            test_response = self.generate_response("Hello", "Test context")
            return len(test_response) > 0
        except Exception as e:
            logger.error(f"OpenRouter health check failed: {e}")
            return False