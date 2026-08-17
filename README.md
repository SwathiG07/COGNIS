# Cognis 🧠
### Autonomous AI Data Scientist

Cognis is an autonomous data-science orchestration platform that bridges the gap between raw datasets and executive intelligence. By combining traditional machine learning (XGBoost, LightGBM) with generative AI (Google Gemini), it automates the end-to-end data lifecycle: from profiling and leakage detection to hyperparameter tuning and SHAP-based explainability, finally synthesizing the results into a strategic business report.

![Python](https://img.shields.io/badge/Python-3.12+-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-009688?logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-15-black?logo=next.js&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-0.1+-orange?logo=langchain&logoColor=white)
![Gemini](https://img.shields.io/badge/Google_Gemini-API-4285F4?logo=google&logoColor=white)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-purple)
![SQLite](https://img.shields.io/badge/Database-SQLite-003B57?logo=sqlite&logoColor=white)

---

## The Problem
The traditional machine learning workflow is heavily fragmented and manual. 
A data scientist typically inspects a raw CSV, runs pandas profiling to find quality issues, writes bespoke preprocessing scripts to handle missing values and encoding, trains competing models (e.g., LightGBM vs. XGBoost), evaluates them across folds, runs SHAP to explain the predictions, and finally spends hours translating the mathematical metrics into a PowerPoint for stakeholders.

Cognis orchestrates this entire workflow asynchronously through a single system, ensuring that data is modeled mathematically while insights are presented strategically.

---

## What is Cognis?

**Traditional Workflow:** Human manually inspects dataset → writes preprocessing code → trains models → compares metrics → creates SHAP analysis → writes report.

**Cognis Workflow:**
1. **User:** Uploads dataset via UI.
2. **Cognis Orchestration Layer:** LangGraph coordinates specialized analysis and training nodes.
3. **Machine Learning Experiments:** Automated preprocessing, feature engineering, and model training.
4. **Explainability:** SHAP generates global feature importance.
5. **AI-Generated Interpretation:** Gemini synthesizes the technical findings.
6. **Results Dashboard:** User views real-time progress and final strategic insights.

---

## Architecture

```mermaid
graph TD
    UI[Next.js 15 / React Frontend]
    API[FastAPI Backend]
    LG[LangGraph Orchestration Layer]
    DB[(SQLite / SQLAlchemy)]
    SSE[SSE Event Stream]
    
    UI -- REST API + SSE --> API
    API -- Triggers --> LG
    API -- Saves State --> DB
    LG -- Persists Intermediate Results --> DB
    DB -- Streams Updates --> SSE
    SSE -- Real-time Updates --> UI

    subgraph LangGraph Nodes
        P[Profiler] --> L[Leakage Detection]
        L --> C[AI Consultation]
        C --> PRE[Preprocessing]
        PRE --> FE[Feature Engineering]
        FE --> T[Training]
        T --> OT[Optimized Training]
        OT --> EV[Evaluation]
        EV --> SH[SHAP Explainability]
        SH --> ES[Executive Summary]
    end
    
    subgraph ML / AI Layer
        ML_TRAD[Scikit-learn / LightGBM / XGBoost]
        ML_EXP[SHAP]
        LLM[Google Gemini API]
    end

    LG -.-> ML_TRAD
    LG -.-> ML_EXP
    LG -.-> LLM
```

---

## Orchestration Layer

Cognis relies on **LangGraph** rather than monolithic scripts or simple linear pipelines. LangGraph was chosen because it provides:
- **Shared pipeline state:** A single Pydantic schema passed between nodes.
- **Node-based execution:** Clean separation of responsibilities.
- **Persistence of intermediate results:** Easy debugging and UI integration.
- **Real-time progress reporting:** Each node transition emits an event for the frontend.

### Node Breakdown

| Node | Purpose | Input | Output | Technology |
|---|---|---|---|---|
| **Profiler** | Analyzes schema, missing values, and distributions | Raw Dataset | Dataset profile JSON | pandas, numpy |
| **Leakage** | Detects highly correlated features that artificially inflate performance | Profile & Dataset | Leakage risk warnings | pandas, scipy |
| **Consultation** | Uses LLM to assess data health before training | Leakage & Profile | Strategic preprocessing plan | Gemini API |
| **Preprocessing** | Handles imputation, scaling, and categorical encoding | Raw Dataset & Target | Cleaned Data & `CognisPreprocessor` | scikit-learn |
| **Feature Engineering** | Generates polynomial, interaction, and temporal features | Cleaned Data | Enhanced Dataset | pandas |
| **Training** | Trains baseline models to evaluate architecture fit | Enhanced Dataset | Baseline metrics | LightGBM, XGBoost, Sklearn |
| **Optimized Training** | Performs hyperparameter tuning on the winning baseline | Winning Architecture | Optimized model object | LightGBM, XGBoost, Sklearn |
| **Evaluation** | Calculates rigorous CV metrics (F1, AUC, Accuracy, Recall) | Optimized Model | Final metrics | scikit-learn |
| **Explainability** | Generates SHAP values for the winning model | Model & Test Data | Global feature importance | SHAP |
| **Executive Summary** | Translates metrics and SHAP into a business report | All previous JSONs | Final Executive Report | Gemini API |

---

## Data Flow & Pipeline

1. **Profiling & Quality Diagnosis:** Calculates memory footprint, class imbalance, cardinality, and missingness.
2. **Leakage Detection:** Computes correlations against the target to warn if a feature perfectly predicts the outcome (e.g., `account_closed_date` for a churn model).
3. **AI Consultation:** Gemini analyzes the profile and leakage reports to formulate a human-readable assessment.
4. **Preprocessing:** Automatically imputes numerical missing values (median), encodes categoricals (one-hot or ordinal), and scales features (StandardScaler).
5. **Feature Engineering:** Creates interaction terms (multiplication) between high-variance numerical features.
6. **Model Comparison:** Trains Logistic Regression, Random Forest, LightGBM, and XGBoost baselines.
7. **Winner Selection:** Selects the best baseline based on F1-score (classification) or R2 (regression).
8. **Explainability:** Calculates global SHAP drivers.
9. **Executive Intelligence:** Gemini writes the final business strategy.

---

## Experimentation & Model Selection

Cognis implements a rigorous, automated tournament to select the best model:

1. **Train/Test Split:** Stratified splitting ensures class balance.
2. **Baselines:** The system trains `LogisticRegression`, `RandomForestClassifier`, `LGBMClassifier`, and `XGBClassifier`.
3. **Comparison:** Models are ranked by primary metric (F1 for classification).
4. **Optimization:** The winning model undergoes targeted hyperparameter tuning.

*Why these models?*
- **LightGBM:** Exceptionally fast gradient boosting, handles categorical features natively, strong performance on tabular data.
- **XGBoost:** Extremely robust gradient boosting baseline, industry standard for non-linear tabular modeling.

---

## Explainability (SHAP)

Machine learning models shouldn't be black boxes. Cognis integrates **SHAP** (SHapley Additive exPlanations) to explain predictions mathematically.

**Flow:** Model prediction → SHAP values → Global feature importance.

The system extracts:
- **Top Positive Drivers:** Features pushing predictions towards the positive class (e.g., Churn = True).
- **Top Negative Drivers:** Features pushing predictions towards the negative class.

---

## Traditional ML vs. Generative AI (Gemini)

Cognis clearly separates predictive modeling from generative intelligence. **Gemini does not make predictions.**

**Traditional ML (Scikit-learn, XGBoost, LightGBM):**
- Learns mathematical patterns.
- Produces rigorous metrics (AUC, F1, ROC).
- Generates exact SHAP values.

**Generative AI (Google Gemini via `langchain-google-genai`):**
- Interprets the Profiler's statistical outputs.
- Flags logical risks in the Leakage report.
- Translates SHAP drivers and cross-validation metrics into an Executive Summary.

---

## Real-Time Execution (SSE)

Cognis provides deep observability into the asynchronous ML pipeline using **Server-Sent Events (SSE)**.

Instead of a generic loading spinner, the FastAPI backend streams LangGraph state transitions directly to the Next.js frontend in real-time.

**Recruiter/User Experience:**
* Profiler → *Running...* → *Completed*
* Leakage Detection → *Running...* → *Completed*
* Training → *Running...*

This architecture was chosen over WebSockets because pipeline updates are strictly unidirectional (server-to-client), making SSE lighter and easier to implement over standard HTTP.

---

## API Architecture

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/datasets/upload` | Uploads raw CSV and initializes project. |
| `POST` | `/api/pipelines/start` | Triggers the asynchronous LangGraph orchestration. |
| `GET` | `/api/stream/pipelines/{run_id}` | SSE endpoint streaming real-time LangGraph state updates. |
| `GET` | `/api/pipelines/{run_id}` | Returns core pipeline status and configuration. |
| `GET` | `/api/pipelines/{run_id}/consultation` | Returns Gemini's initial data health assessment. |
| `GET` | `/api/pipelines/{run_id}/leaderboard` | Returns ranked baseline model metrics and training times. |
| `GET` | `/api/pipelines/{run_id}/explanations` | Returns SHAP global importance data. |
| `GET` | `/api/pipelines/{run_id}/executive-summary`| Returns Gemini's final synthesized business report. |

---

## Database & State Management

Cognis uses **SQLite** with **SQLAlchemy (Async)** for local persistence.
- `projects`: High-level workspaces.
- `datasets`: Stores file paths, row/col counts, and the massive JSON dumps of intermediate artifacts (`profile_json`, `leakage_json`, `executive_summary_json`).
- `pipeline_runs`: Tracks execution status (`pending`, `running`, `completed`, `partial_success`).
- `run_events`: Append-only event log used to drive the SSE stream.

---

## Technology Stack

| Layer | Technology | Why |
|---|---|---|
| **Frontend** | Next.js 15, React 19, Tailwind CSS | Server components, modern styling, and fast rendering. |
| **Backend** | FastAPI, Python 3.12 | Async-first, high performance, automatic OpenAPI documentation. |
| **Orchestration** | LangGraph | Graph-based state machine perfect for multi-agent ML workflows. |
| **Database** | SQLite, SQLAlchemy Async | Zero-setup local persistence with strict ORM schemas. |
| **LLM** | Google Gemini | Fast, large-context reasoning for translating math to strategy. |
| **Machine Learning** | LightGBM, XGBoost, Scikit-learn | Industry standards for tabular data modeling. |
| **Explainability** | SHAP | Game-theoretic approach to feature importance. |
| **Visualization** | Recharts, shadcn/ui | Beautiful, accessible, and responsive charting. |

---

## What Makes Cognis Different?

1. **AI Orchestration, not just LLM wrappers:** Gemini is strictly scoped to translation and strategy; traditional ML handles the actual predictive math.
2. **Real-time Observable Pipeline:** The SSE architecture proves that long-running ML tasks can be presented with modern UX.
3. **Automated Leakage Detection:** Implements proactive checks that prevent the most common trap in junior data science projects (target leakage).
4. **Explainable Selection:** Does not just pick a model; it runs SHAP to explain *why* the model makes decisions.
5. **Executive Translation:** The final output is an executive strategy report, bridging the gap between engineers and stakeholders.

---

## Limitations

To be completely transparent, the current implementation has strict constraints:
- **Supported Datasets:** CSV only. Max tested size ~50MB (due to local synchronous ML training blocking the event loop in certain nodes).
- **Task Types:** Currently optimized exclusively for **Binary Classification**. Regression is scaffolded but not fully supported in the UI.
- **Explainability:** Only supports Global Feature Importance. Local/row-level SHAP explanations are not persisted to the DB to save space.
- **Deployment:** SQLite restricts horizontal scaling. It is built as a single-tenant local application.
- **Security:** No authentication or multi-user isolation is implemented.

---

## V2 Roadmap

### V1 / Current
- [x] LangGraph Pipeline Orchestration
- [x] XGBoost & LightGBM Training
- [x] SHAP Global Feature Importance
- [x] Gemini-powered Executive Summary
- [x] Real-time SSE UI

### V2 / Planned
- [ ] Multiclass Classification & Regression Support
- [ ] Local SHAP Explanations (Row-level insights)
- [ ] Celery/Redis integration for true background workers (unblocking the FastAPI event loop)
- [ ] PostgreSQL migration for multi-tenant support

---

## How to Run

### Prerequisites
- Node.js (v18+)
- Python (v3.12+)
- [uv](https://github.com/astral-sh/uv) (Python package manager)

### 1. Environment Variables
Create a `.env` file in the `backend/` directory:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
DB_PATH=sqlite+aiosqlite:///data/cognis.db
```
*⚠️ NEVER commit your `.env` file!*

### 2. Backend Setup (Windows)
```powershell
cd backend
uv venv
.\.venv\Scripts\activate
uv pip install -r pyproject.toml
uvicorn app.main:app --reload --port 8000
```
*(For Linux/macOS, use `source .venv/bin/activate`)*

### 3. Frontend Setup
```powershell
cd frontend
npm install
npm run dev
```

Open your browser to `http://localhost:3000`.

---

## Interview Talking Points

*If you are interviewing me about Cognis, ask me about:*
- How I handled **asynchronous pipeline execution** and mitigated event-loop blocking during ML training.
- Why **LangGraph state management** was superior to standard linear pipelines for this use case.
- The **SSE architecture** and how the frontend recovers from connection drops.
- How I designed the **frontend/backend contract** for the complex, nested JSON artifacts.
- The graceful degradation of the pipeline (e.g., using `partial_success` if the LLM API rate-limits, ensuring the trained ML model is still saved).
