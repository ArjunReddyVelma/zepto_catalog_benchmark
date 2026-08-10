# Support Assistant Module

This module implements a Retrieval-Augmented Generation (RAG) customer support assistant for Zepto. It is built using ChromaDB, LangGraph, FastAPI, and Sentence-Transformers.

The assistant is configured to run in a deterministic, fully offline **Mock Mode** by default (`MOCK_LLM=1`), requiring no API keys or internet access. It also includes an optional **Real LLM Mode** (`MOCK_LLM=0`) that integrates with the Groq API.

---

## Installation & Local Execution

1. **Install Dependencies**:
   ```bash
   pip3 install fastapi uvicorn chromadb sentence-transformers langgraph requests pydantic
   ```

2. **Start the API Server**:
   Run the FastAPI server locally using uvicorn:
   ```bash
   python3 -m uvicorn support_assistant.main:app --host 127.0.0.1 --port 7860
   ```
   On startup, the application reads the 8 policy documents from `support_assistant/docs/`, embeds them using a local `all-MiniLM-L6-v2` transformer model, and indexes them in ChromaDB.

3. **Query the API**:
   You can query the server using curl:
   ```bash
   curl -X POST http://127.0.0.1:7860/ask \
     -H "Content-Type: application/json" \
     -d '{"query": "What is the return policy for perishables?"}'
   ```

---

## Running with Docker

You can containerize and run this service locally using the provided `Dockerfile`.

1. **Build the Docker Image**:
   ```bash
   docker build -t zepto-support-assistant -f support_assistant/Dockerfile support_assistant/
   ```

2. **Run the Container**:
   ```bash
   docker run -p 7860:7860 zepto-support-assistant
   ```
   This exposes the `/ask` endpoint on port `7860` of your machine.

---

## RAG Pipeline Architecture

```
        +----------------------------------------+
        | Ingestion (Local docs/ Text Ingestion) |
        +-------------------+--------------------+
                            |
                            v
      +---------------------++--------------------+
      |  Embedding Model    |  all-MiniLM-L6-v2  |
      +---------------------+--------------------+
                            |
                            v
      +---------------------+--------------------+
      |  Vector Database    |  ChromaDB          |
      +---------------------+--------------------+
                            |
                            v
      +---------------------+--------------------+
      |  LangGraph Agent    |  StateGraph        |
      |                     |                    |
      |   1. classify_intent                     |
      |         |                                |
      |         v (Routing Decision)             |
      |   2. retrieve_and_answer (policy query)  |
      |      OR direct_answer (general query)    |
      +---------------------+--------------------+
                            |
                            v
      +---------------------+--------------------+
      |  Output Validation  |  Pydantic JSON     |
      +---------------------+--------------------+
```

### Pipeline Flow:
1. **Ingestion**: The text corpus of 8 documents (`doc_01.txt` ... `doc_08.txt`) under `support_assistant/docs/` describes Zepto's delivery, refund, and support policies. These are loaded into memory on FastAPI startup.
2. **Embedding**: Documents are encoded into 384-dimensional dense vectors using a local instance of the `all-MiniLM-L6-v2` SentenceTransformer model (no external API calls).
3. **Retrieval**: Vectors are stored in a local persistent ChromaDB collection (`zepto_policies`). When a query is routed to `retrieve_and_answer`, ChromaDB queries the collection using cosine similarity to return the top 3 matching chunks.
4. **Generation**:
   - **Mock Mode (`MOCK_LLM=1` / Default)**: Nodes execute local deterministic code.
     - `classify_intent`: Checks for keywords (`delivery`, `return`, etc.).
     - `retrieve_and_answer`: Extracts the first 200 characters of the top chunk and returns a canned answer: `"Based on the retrieved context: {snippet}"`.
     - `direct_answer`: Returns a static canned message: `"I can only answer questions about Zepto policies right now."`.
   - **Real LLM Mode (`MOCK_LLM=0`)**: Nodes execute API requests to the Groq backend.
     - `classify_intent`: Calls the LLM to classify query intent.
     - `retrieve_and_answer`: Uses a structured prompt skeleton (Role-Context-Task-Format-Length) with few-shot examples and negative constraints. Validates output structure with Pydantic; if it fails, it applies corrective self-healing instructions up to 2 times.
     - `direct_answer`: Calls the LLM directly to answer general queries.

---

## Verified API Call Logs (Mock Mode)

Below are the actual JSON responses returned by the FastAPI server under default mock settings:

### Test Case 1: Policy Question (Triggers Retrieval)
* **Query**: `"What is the return policy for perishables?"`
* **Intent Routing**: `policy_question` -> `retrieve_and_answer`
* **Response JSON**:
```json
{
  "answer": "Based on the retrieved context: Grocery and perishable items may be reported for a return within 24 hours of delivery if damaged, spoiled, or incorrect; non-perishable packaged items may be returned within 7 days of delivery in unop...",
  "sources": [
    "doc_02"
  ],
  "confidence": 1.0
}
```

### Test Case 2: General Question (Direct Response)
* **Query**: `"What is the capital of France?"`
* **Intent Routing**: `general_question` -> `direct_answer`
* **Response JSON**:
```json
{
  "answer": "I can only answer questions about Zepto policies right now.",
  "sources": [],
  "confidence": 1.0
}
```
