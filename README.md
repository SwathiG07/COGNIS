# Cognis 🧠 - Autonomous AI Data Scientist

Cognis is an advanced, autonomous AI-driven platform that acts as your personal Principal Data Scientist. It takes raw CSV datasets and automatically profiles, cleans, engineers features, trains models, evaluates metrics, and provides executive-level business insights—all orchestrated by an intelligent multi-agent AI system.

![Cognis Dashboard](frontend/screenshot_realistic.png)

## 🚀 Key Features

*   **Autonomous Pipeline:** Upload a dataset and let the AI handle the entire machine learning lifecycle from data ingestion to executive reporting.
*   **Intelligent Data Profiling:** Automatically detects data types, missing values, class imbalance, and cardinality.
*   **Leakage Detection:** Advanced statistical checks to identify and prevent target leakage before model training.
*   **Automated Feature Engineering:** Generates domain-specific features, handles missing values, applies scaling, and encodes categorical variables.
*   **Model Leaderboard:** Trains multiple models (XGBoost, LightGBM, Random Forest, Logistic Regression) and ranks them to select the best performer.
*   **Explainability (SHAP):** Generates global feature importance and positive/negative predictive drivers to explain *how* the model makes decisions.
*   **Executive Strategy Report:** Uses Gemini LLM to synthesize complex ML metrics into a business-friendly strategic report, highlighting ROI, risks, and actionable takeaways.

## 🏗️ Architecture

Cognis uses a modern, decoupled architecture with a Python/FastAPI backend and a React/Next.js frontend. The core AI orchestration is built on **LangGraph**.

### The Multi-Agent Workflow
The backend utilizes LangGraph to create a state machine that routes data through specialized AI "nodes". Each node acts as an expert in a specific domain:
1.  **Profiler Node:** Analyzes the raw dataset shape, types, and distributions.
2.  **Leakage Node:** Checks for highly correlated features that might cause target leakage.
3.  **Consultation Node (AI Manager):** Uses Gemini to review the profile and leakage reports, generating a strategic plan.
4.  **Preprocessing & Feature Engineering Nodes:** Cleans data and generates new predictive features.
5.  **Training Node:** Trains baseline models.
6.  **Optimized Training Node:** Hyperparameter tunes the winning model architecture.
7.  **Evaluation Node:** Calculates rigorous metrics (F1, AUC, Accuracy) across cross-validation folds.
8.  **Explainer Node:** Uses SHAP to extract feature importance drivers.
9.  **Executive Summary Node:** Synthesizes the entire pipeline into a final text report using Gemini.

## 💻 Technology Stack

### Backend
*   **Language:** Python 3.12+
*   **Web Framework:** FastAPI (Async API design)
*   **Database:** SQLite with SQLAlchemy (Asyncio)
*   **AI/Orchestration:** LangGraph, LangChain, Google Gemini API (`langchain-google-genai`)
*   **Machine Learning:** Scikit-Learn, LightGBM, XGBoost, Polars, Pandas
*   **Explainability:** SHAP
*   **Package Management:** `uv`

### Frontend
*   **Framework:** Next.js 15 (React 19)
*   **Styling:** Tailwind CSS + Vanilla CSS (`globals.css`)
*   **Components:** shadcn/ui, Radix UI primitives, Lucide Icons
*   **Data Fetching:** TanStack Query (React Query)
*   **Charts:** Recharts

## 🛠️ Getting Started

### Prerequisites
*   Node.js (v18+)
*   Python (v3.12+)
*   A Google Gemini API Key

### Backend Setup
1. Navigate to the backend directory: `cd backend`
2. Set up the virtual environment: `uv venv`
3. Activate the virtual environment: `.\.venv\Scripts\activate` (Windows) or `source .venv/bin/activate` (Mac/Linux)
4. Install dependencies: `uv pip install -r pyproject.toml`
5. Set your Gemini API key: Create a `.env` file and add `GOOGLE_API_KEY=your_key_here`
6. Run the server: `uvicorn app.main:app --reload --port 8000`

### Frontend Setup
1. Navigate to the frontend directory: `cd frontend`
2. Install dependencies: `npm install`
3. Run the development server: `npm run dev`
4. Open your browser and navigate to `http://localhost:3000`

## 📊 Usage
1. Open the web interface.
2. Click **New Analysis**.
3. Upload a CSV dataset (e.g., Titanic survival dataset, customer churn).
4. Specify the target column you want to predict.
5. Watch the real-time event stream as the autonomous agents process the data.
6. Explore the results dashboard (Overview, Explainability, Executive Report).

## 🔒 License
This project is proprietary and confidential.
