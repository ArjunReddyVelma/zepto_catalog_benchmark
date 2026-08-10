import os
import json
import requests
from typing import TypedDict, List, Optional
from fastapi import FastAPI
from pydantic import BaseModel, Field
import chromadb
from sentence_transformers import SentenceTransformer
from langgraph.graph import StateGraph, END

# Define paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(BASE_DIR, "docs")
DB_DIR = os.path.join(BASE_DIR, "db")

# Ensure DB path exists
os.makedirs(DB_DIR, exist_ok=True)

# ---------------------------------------------------------
# 1. Custom Local Embedding Function using SentenceTransformer
# ---------------------------------------------------------
from chromadb import EmbeddingFunction, Documents, Embeddings

class LocalEmbeddingFunction(EmbeddingFunction):
    def __init__(self):
        # Load the MiniLM model locally
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        
    def __call__(self, input: Documents) -> Embeddings:
        # Encodes the input texts and returns a list of lists of floats
        return self.model.encode(list(input)).tolist()
        
    def name(self) -> str:
        return "local_minilm"

# Initialize ChromaDB Client with local persistence
chroma_client = chromadb.PersistentClient(path=DB_DIR)
emb_fn = LocalEmbeddingFunction()
collection = chroma_client.get_or_create_collection(
    name="zepto_policies", 
    embedding_function=emb_fn
)

# ---------------------------------------------------------
# 2. Pydantic Request & Response schemas
# ---------------------------------------------------------
class QueryRequest(BaseModel):
    query: str

class SupportResponse(BaseModel):
    answer: str = Field(description="The final answer to the user's query.")
    sources: List[str] = Field(description="List of document IDs (e.g. ['doc_01']) used to answer, empty for general questions.")
    confidence: float = Field(description="Confidence score between 0.0 and 1.0.")

# ---------------------------------------------------------
# 3. Prompt Template
# ---------------------------------------------------------
PROMPT_TEMPLATE = """
Role: You are an expert Customer Support Assistant for Zepto.

Context:
{context}

Task: Answer the customer's query based strictly on the provided context. If the answer cannot be found in the context, respond with "I cannot find the answer in the policy documents."

Negative Constraints:
- Do not make assumptions or extrapolate beyond the provided text.
- Do not answer using any external or general knowledge not explicitly present in the provided context.

Format:
Return your answer in the following JSON format:
{{
  "answer": "Your answer text here.",
  "sources": ["doc_01", "doc_02"],
  "confidence": 0.95
}}

Length Constraints:
Keep the answer concise and direct, under 3 sentences.

Examples:
Query: Can I get my money back in cash for a gift card?
Context: doc_07 - Gift Cards: "Gift card balance cannot be redeemed for cash except where required by law."
Response:
{{
  "answer": "Gift card balance cannot be redeemed for cash unless required by law.",
  "sources": ["doc_07"],
  "confidence": 1.0
}}

Query: {query}
Response:
"""

# Helper to call real LLM (Groq API)
def call_real_llm(system_prompt: str, user_prompt: str, json_mode: bool = False) -> Optional[str]:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("GROQ_API_KEY not found in environment. Falling back.")
        return None
        
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "llama-3.3-70b-specdec",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0.0
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
        
    try:
        response = requests.post(url, json=payload, headers=headers, timeout=15)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    except Exception as e:
        print(f"Error calling Groq: {e}")
        return None

# ---------------------------------------------------------
# 4. LangGraph Setup
# ---------------------------------------------------------
class AgentState(TypedDict):
    query: str
    intent: str  # 'policy_question' or 'general_question'
    answer: str
    sources: List[str]
    confidence: float
    retry_count: int

# Node 1: Intent Classification
def classify_intent_node(state: AgentState) -> dict:
    query = state["query"]
    is_mock = os.environ.get("MOCK_LLM", "1") != "0"
    
    if is_mock:
        # Heuristic keyword matching
        keywords = ["delivery", "return", "refund", "membership", "tracking", "cancel", "gift card", "support hours"]
        query_lower = query.lower()
        intent = "policy_question" if any(kw in query_lower for kw in keywords) else "general_question"
        print(f"[Mock Mode] Classified intent for '{query}': {intent}")
        return {"intent": intent, "retry_count": 0}
    else:
        # Real LLM Classification
        system_prompt = (
            "You are an intent classifier. Classify the user query as either "
            "'policy_question' (if it asks about Zepto delivery, returns, refunds, membership, tracking, cancellations, gift cards, or support hours) "
            "or 'general_question' (for anything else). Respond with ONLY the intent string."
        )
        user_prompt = f"Query: {query}"
        res = call_real_llm(system_prompt, user_prompt)
        
        intent = "general_question"
        if res:
            res_clean = res.strip().lower()
            if "policy" in res_clean:
                intent = "policy_question"
                
        print(f"[Real Mode] Classified intent for '{query}': {intent}")
        return {"intent": intent, "retry_count": 0}

# Node 2: Retrieve and Answer (for policy_question)
def retrieve_and_answer_node(state: AgentState) -> dict:
    query = state["query"]
    is_mock = os.environ.get("MOCK_LLM", "1") != "0"
    
    # Cosine-similarity retrieval from ChromaDB (runs for real in both modes)
    results = collection.query(
        query_texts=[query],
        n_results=3
    )
    
    retrieved_docs = results["documents"][0] if results["documents"] else []
    retrieved_ids = results["ids"][0] if results["ids"] else []
    
    if not retrieved_docs:
        return {
            "answer": "I cannot find any relevant policy documents to answer your question.",
            "sources": [],
            "confidence": 0.0
        }
        
    if is_mock:
        # Mock mode generation: return a canned templated answer based on top chunk snippet
        top_snippet = retrieved_docs[0][:200]
        answer = f"Based on the retrieved context: {top_snippet}..."
        sources = [retrieved_ids[0]]
        confidence = 1.0
        print(f"[Mock Mode] Generated policy answer using source {sources}")
        return {"answer": answer, "sources": sources, "confidence": confidence}
    else:
        # Real LLM generation with Structured Prompt
        context_str = ""
        for doc_id, doc_text in zip(retrieved_ids, retrieved_docs):
            context_str += f"[{doc_id}] {doc_text}\n"
            
        system_prompt = "You are a customer support agent. Answer only based on the provided context."
        user_prompt = PROMPT_TEMPLATE.format(context=context_str, query=query)
        
        # Retry loop for Pydantic Schema Validation
        ans_text = ""
        sources = []
        confidence = 0.5
        success = False
        
        for attempt in range(3):
            # If it's a retry, append correction instruction
            current_user_prompt = user_prompt
            if attempt > 0:
                current_user_prompt += (
                    f"\n\nCorrection instruction (Attempt {attempt+1}): "
                    "Your previous response was not valid JSON. Ensure you output exactly: "
                    '{"answer": "string", "sources": ["doc_XX"], "confidence": float}. Do not include extra text.'
                )
                
            res = call_real_llm(system_prompt, current_user_prompt, json_mode=True)
            if res:
                try:
                    data = json.loads(res)
                    # Validate schema fields
                    ans_text = data.get("answer", "")
                    sources = data.get("sources", [])
                    confidence = float(data.get("confidence", 0.9))
                    success = True
                    break
                except (json.JSONDecodeError, ValueError, TypeError) as e:
                    print(f"Validation attempt {attempt+1} failed: {e}")
                    
        if not success:
            # Fallback if retry limits are exceeded
            ans_text = f"Error: Failed to generate a validated JSON response from the LLM after retries."
            sources = []
            confidence = 0.0
            
        print(f"[Real Mode] Generated policy answer with success status {success}")
        return {"answer": ans_text, "sources": sources, "confidence": confidence}

# Node 3: Direct Answer (for general_question)
def direct_answer_node(state: AgentState) -> dict:
    query = state["query"]
    is_mock = os.environ.get("MOCK_LLM", "1") != "0"
    
    if is_mock:
        answer = "I can only answer questions about Zepto policies right now."
        print("[Mock Mode] Direct general answer returned.")
        return {"answer": answer, "sources": [], "confidence": 1.0}
    else:
        system_prompt = "You are a customer support agent. For general questions, politely refuse to answer."
        user_prompt = f"Query: {query}"
        res = call_real_llm(system_prompt, user_prompt)
        answer = res.strip() if res else "I can only answer questions about Zepto policies right now."
        print("[Real Mode] Direct general answer returned.")
        return {"answer": answer, "sources": [], "confidence": 0.8}

# Conditional Routing Edge
def route_intent(state: AgentState) -> str:
    return state["intent"]

# Construct Graph
workflow = StateGraph(AgentState)
workflow.add_node("classify_intent", classify_intent_node)
workflow.add_node("retrieve_and_answer", retrieve_and_answer_node)
workflow.add_node("direct_answer", direct_answer_node)

workflow.set_entry_point("classify_intent")
workflow.add_conditional_edges(
    "classify_intent",
    route_intent,
    {
        "policy_question": "retrieve_and_answer",
        "general_question": "direct_answer"
    }
)
workflow.add_edge("retrieve_and_answer", END)
workflow.add_edge("direct_answer", END)

# Compile Graph
graph_app = workflow.compile()

# ---------------------------------------------------------
# 5. FastAPI Application Wrapper
# ---------------------------------------------------------
app = FastAPI(title="Zepto Customer Support Assistant")

@app.on_event("startup")
def startup_event():
    # Ingest corpus into ChromaDB if collection is empty
    if collection.count() == 0:
        print("ChromaDB collection is empty. Ingesting documents...")
        for i in range(1, 9):
            doc_filename = f"doc_{i:02d}.txt"
            doc_path = os.path.join(DOCS_DIR, doc_filename)
            if os.path.exists(doc_path):
                with open(doc_path, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                collection.add(
                    documents=[content],
                    ids=[f"doc_{i:02d}"],
                    metadatas=[{"source": doc_filename}]
                )
                print(f"Ingested {doc_filename}")
        print(f"Ingestion completed. Total documents in ChromaDB: {collection.count()}")
    else:
        print(f"ChromaDB collection loaded. Documents in DB: {collection.count()}")

@app.post("/ask", response_model=SupportResponse)
def ask_question(request: QueryRequest):
    # Run the query through the LangGraph application
    initial_state = {
        "query": request.query,
        "intent": "",
        "answer": "",
        "sources": [],
        "confidence": 0.0,
        "retry_count": 0
    }
    
    final_state = graph_app.invoke(initial_state)
    
    return SupportResponse(
        answer=final_state["answer"],
        sources=final_state["sources"],
        confidence=final_state["confidence"]
    )
