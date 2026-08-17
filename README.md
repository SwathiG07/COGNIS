# Cognis 🧠
### Autonomous AI Data Scientist

Cognis is an autonomous data-science orchestration platform. By combining traditional machine learning (XGBoost, LightGBM) with generative AI (Google Gemini), it automates the end-to-end data lifecycle: profiling, leakage detection, hyperparameter tuning, SHAP explainability, and executive reporting.

![Python](https://img.shields.io/badge/Python-3.12+-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-009688?logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-15-black?logo=next.js&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-0.1+-orange?logo=langchain&logoColor=white)
![Gemini](https://img.shields.io/badge/Google_Gemini-API-4285F4?logo=google&logoColor=white)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-purple)
![SQLite](https://img.shields.io/badge/Database-SQLite-003B57?logo=sqlite&logoColor=white)

---

## 🚀 The Pipeline
**User Uploads CSV** → **LangGraph Orchestration** → **ML Experiments** → **SHAP Explainability** → **AI Synthesis** → **Dashboard**

---

## 🏗️ Architecture

```mermaid
graph TD
    UI[Next.js Frontend] <--> |REST API + SSE| API[FastAPI Backend]
    
    API --> LG[LangGraph Orchestration]
    LG -.-> ML[Scikit-learn / LightGBM / XGBoost]
    LG -.-> SH[SHAP]
    LG -.-> LLM[Google Gemini API]
    
    LG --> DB[(SQLite Database)]
    DB --> |Streams| SSE[SSE Event Stream]
    SSE --> UI
```

---

## 🧠 LangGraph Orchestration Layer

Cognis relies on **LangGraph** for multi-agent state management and asynchronous node execution.

| Node | Purpose |
|---|---|
| **Profiler** | Analyzes schema, missing values, and distributions. |
| **Leakage** | Detects highly correlated features that artificially inflate performance. |
| **Consultation** | Gemini assesses data health before training. |
| **Preprocessing** | Handles imputation, scaling, and categorical encoding. |
| **Feature Engineering** | Generates polynomial, interaction, and temporal features. |
| **Training** | Trains baselines (LightGBM, XGBoost, Sklearn) and selects the best via F1-score. |
| **Optimized Training** | Hyperparameter tunes the winning architecture. |
| **Evaluation** | Calculates rigorous CV metrics (F1, AUC, Accuracy, Recall). |
| **Explainability** | Extracts global feature importance using SHAP. |
| **Executive Summary**| Translates metrics and SHAP into a business report using Gemini. |

---

## 🤖 Traditional ML vs. Generative AI

Cognis strictly separates predictive modeling from generative intelligence.

**Traditional ML (Scikit-learn, XGBoost, LightGBM):**
* Learns mathematical patterns.
* Produces rigorous metrics (AUC, F1).
* Generates exact SHAP values.

**Generative AI (Google Gemini via `langchain-google-genai`):**
* Interprets statistical outputs.
* Translates SHAP drivers and metrics into a strategic Executive Summary.
* *Gemini does not make predictions.*

---

## ⚡ Real-Time Execution (SSE)

Cognis provides deep observability into the asynchronous ML pipeline using **Server-Sent Events (SSE)**.
Instead of a generic loading spinner, the FastAPI backend streams LangGraph state transitions directly to the Next.js frontend in real-time, providing immediate feedback as each node completes.

---

## 🛠️ Technology Stack

| Layer | Technology | Why |
|---|---|---|
| **Frontend** | Next.js 15, React 19, Tailwind | Server components, modern styling, and fast rendering. |
| **Backend** | FastAPI, Python 3.12 | Async-first, high performance, automatic OpenAPI docs. |
| **Orchestration**| LangGraph | Graph-based state machine for multi-agent workflows. |
| **Database** | SQLite, SQLAlchemy Async | Zero-setup local persistence with strict ORM schemas. |
| **LLM** | Google Gemini | Fast, large-context reasoning for translating math to strategy. |
| **Machine Learning**| LightGBM, XGBoost, Scikit-learn | Industry standards for tabular data modeling. |

---

## ⚠️ Limitations & V2 Roadmap

**Current Limitations:**
- **Supported Datasets:** CSV only. Max tested size ~50MB.
- **Task Types:** Currently optimized exclusively for **Binary Classification**.
- **Deployment:** Single-tenant local application (SQLite restricts horizontal scaling).

**V2 Roadmap:**
- [ ] Multiclass Classification & Regression Support
- [ ] Local SHAP Explanations (Row-level insights)
- [ ] PostgreSQL migration for multi-tenant support

---

## 💻 How to Run

### 1. Environment Variables
Create a `.env` file in the `backend/` directory:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
DB_PATH=sqlite+aiosqlite:///data/cognis.db
```

### 2. Backend Setup
```powershell
cd backend
uv venv
.\.venv\Scripts\activate
uv pip install -r pyproject.toml
uvicorn app.main:app --reload --port 8000
```

### 3. Frontend Setup
```powershell
cd frontend
npm install
npm run dev
```

Open your browser to `http://localhost:3000`.
