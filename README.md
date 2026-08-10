# Zepto Data & AI Platform Capstone Project

This repository implements the Zepto Data & AI Platform Capstone Project, consisting of three core modules: a data engineering pipeline, a predictive analytics pipeline, and a GenAI customer support assistant.

---

## Project Structure

```
/
├── requirements.txt            # Consolidated project dependencies
├── README.md                   # Root documentation (setup, run steps, design summaries)
│
├── data_pipeline/              # Module 1 - Data Engineering Pipeline
│   ├── scrape_and_load.py      # Scraper, cleaner, and SQLite loader
│   ├── query_db.py             # SQL queries and Pandas verification checks
│   ├── db.sqlite               # Normalized SQLite database file
│   └── README.md               # Data pipeline documentation & query outputs
│
├── analytics/                  # Module 2 - Analytics Pipeline
│   ├── eda.py                  # Dataset profiling, cleaning, and visual EDA
│   ├── modeling.py             # Classifier training, GridSearchCV tuning, and regression
│   ├── titanic.csv             # Offline fallback dataset copy
│   ├── titanic_pipeline.joblib # Serialized scikit-learn machine learning pipeline
│   ├── README.md               # Model comparison tables and written interpretations
│   └── charts/                 # Directory containing all saved EDA and evaluation plots
│
└── support_assistant/          # Module 3 - Support Assistant
    ├── main.py                 # FastAPI, local ChromaDB, and LangGraph workflow script
    ├── Dockerfile              # Dockerfile for containerizing the API service
    ├── docs/                   # Text corpus containing the 8 policy files
    ├── db/                     # Directory for persisted local ChromaDB database files
    └── README.md               # Architecture description and example query transcripts
```

---

## Project Setup

This project uses a single **consolidated `requirements.txt`** located at the root of the repository.

1. **Install Dependencies**:
   ```bash
   pip3 install -r requirements.txt
   ```

---

## How to Run the Modules End-to-End

### Module 1 — Data Pipeline
1. Run the scraper and database loader:
   ```bash
   python3 data_pipeline/scrape_and_load.py
   ```
2. Execute the SQLite query suite and Pandas verification checks:
   ```bash
   python3 data_pipeline/query_db.py
   ```

### Module 2 — Analytics Pipeline
1. Run the exploratory profiling, cleaning, and chart generation script:
   ```bash
   python3 analytics/eda.py
   ```
2. Run the stratified train/test split, models evaluation, SMOTE comparison, and GridSearchCV tuning:
   ```bash
   python3 analytics/modeling.py
   ```

### Module 3 — Support Assistant
1. Run the FastAPI server locally:
   ```bash
   python3 -m uvicorn support_assistant.main:app --host 127.0.0.1 --port 7860
   ```
2. Query the server endpoint using curl (Mock Mode):
   ```bash
   curl -X POST http://127.0.0.1:7860/ask -H "Content-Type: application/json" -d '{"query": "What is the return policy for perishables?"}'
   ```
3. To run containerized using Docker:
   ```bash
   docker build -t zepto-support-assistant -f support_assistant/Dockerfile support_assistant/
   docker run -p 7860:7860 zepto-support-assistant
   ```

---

## Design Decisions Summary

### Module 1 — Data Pipeline
- **Scraping**: We selected 3 specific categories (*Travel*, *Mystery*, and *Historical Fiction*) from the sidebar to easily assign category tags. This avoids fetching 60+ individual product detail pages and handles pagination dynamically to retrieve 69 books.
- **Cleaning & Imputation**: Price is parsed into a clean float, ratings are converted from text ("One"..."Five") to integers `1`–`5`, and stock is converted to a boolean. We drop rows with missing titles and use median-imputation for anomalous/missing numeric fields to ensure pipeline robustness.
- **Schema**: Normalised into two tables (`categories` and `books`) related by a Foreign Key, ensuring clean referential integrity.

### Module 2 — Analytics Pipeline
- **Cleaning**: Dropped the `deck` column due to an extremely high missing rate (77.2%), median-imputed the `age` column (19.9% missing), and dropped rows for columns with <5% missing (`embarked`, `embark_town`).
- **Modeling**: Stratified splitting preserves class balance (~38% survival rate) in both splits. Preprocessing pipelines (fitted only on train data to prevent leakages) handle numeric scaling and categorical one-hot encoding.
- **Tuning & Imbalance**: GridSearchCV tunes the Random Forest classifier using out-of-bag validation. SMOTE oversampling is applied strictly to training folds to address class imbalances. A linear regression model forecasts the skewed `fare` feature, exposing heteroscedasticity.

### Module 3 — Support Assistant
- **Local Indexing**: Generates text embeddings locally using `sentence-transformers/all-MiniLM-L6-v2` and stores them in ChromaDB.
- **Orchestration**: A 3-node LangGraph StateGraph acts as an intent router. For policy queries, it fetches relevant docs via cosine similarity and constructs answers. It defaults to a rule-based mock mode for LLM generation but supports real LLM calls (via Groq API) with Pydantic JSON schema retries.
- **APIs & Containers**: Leverages FastAPI for endpoints and a Dockerfile with uvicorn to facilitate local serving and deployment.
