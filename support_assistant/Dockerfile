FROM python:3.9-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV MOCK_LLM=1

WORKDIR /app

# Install system compiler tools for ChromaDB / SQLite extensions if needed
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip and install libraries
RUN pip3 install --no-cache-dir --upgrade pip && \
    pip3 install --no-cache-dir \
    fastapi \
    uvicorn \
    chromadb \
    sentence-transformers \
    langgraph \
    requests \
    pydantic

# Create application directories
RUN mkdir -p /app/support_assistant/docs /app/support_assistant/db

# Copy project files
COPY docs/ /app/support_assistant/docs/
COPY main.py /app/support_assistant/main.py

# Expose FastAPI port
EXPOSE 7860

# Run FastAPI app
CMD ["uvicorn", "support_assistant.main:app", "--host", "0.0.0.0", "--port", "7860"]
