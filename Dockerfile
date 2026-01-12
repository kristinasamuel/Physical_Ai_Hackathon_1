FROM python:3.11-slim

# Set working directory
WORKDIR /src

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all code
COPY . .

# Expose HF port
EXPOSE 7860

# HF entrypoint
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "7860"]
