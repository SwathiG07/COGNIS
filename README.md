<div align="center">
  <img src="https://via.placeholder.com/1200x400/09090b/3b82f6?text=Cognis+|+Autonomous+Data+Science+OS" alt="Cognis Architecture" />
  
  <h3>An Autonomous AI Manager that profiles data, detects leakage, trains models, explains predictions, and writes executive strategy reports.</h3>

  <p>
    <a href="#-project-overview">Overview</a> •
    <a href="#-why-cognis-exists">Why It Exists</a> •
    <a href="#-key-features">Features</a> •
    <a href="#-tech-stack">Tech Stack</a> •
    <a href="#-system-workflow">Workflow</a> •
    <a href="#-installation--local-setup">Installation</a>
  </p>
</div>

---

## 🚀 Project Overview

Cognis transcends traditional AutoML by acting as a **Senior AI Data Scientist**. Powered by a LangGraph orchestration engine, FastAPI streaming, and a Next.js 15 UI, Cognis automates the entire end-to-end machine learning lifecycle. It doesn't just return a model; it provides an LLM-driven strategic consultation, data leakage security sweeps, and interactive SHAP explainability.

Designed to be both highly scalable and visually stunning, Cognis bridges the gap between complex data science operations and intuitive user experiences.

## 💡 Why Cognis Exists

The modern data science lifecycle is plagued by repetitive boilerplate: profiling datasets, writing basic training loops, and generating reports. Cognis was built to eliminate this friction. By delegating routine tabular data tasks to autonomous agents and elite gradient-boosting models (LightGBM/XGBoost), engineers and business leaders can focus entirely on strategic decision-making and deployment.

## 🏗 Architecture Diagram

```mermaid
graph LR
    User([User]) --> UI[Next.js 15 Frontend]
    UI -- "REST / SSE" --> API[FastAPI Backend]
    API --> Orchestrator[LangGraph Engine]
    Orchestrator <--> LLM((Google Gemini))
    Orchestrator <--> ML[LightGBM / XGBoost]
    API <--> DB[(SQLite Async)]
```

*For a deep dive into the system design, view the [Architecture Documentation](docs/architecture.md).*

## ✨ Key Features

- **Autonomous Orchestration**: LangGraph DAG managing 7 discrete intelligent agents and ML nodes.
- **Advanced Leakage Detection**: Automated engine detecting target contamination before training begins.
- **Model Training & Evaluation**: Automated LightGBM and XGBoost training pipelines with intelligent task detection (Binary/Multi-class/Regression).
- **Interactive Explainability**: SHAP (SHapley Additive exPlanations) visualizations bridging the gap between black-box models and human intuition.
- **AI Manager Executive Summary**: Gemini LLM analyzing model performance and dataset risks to generate a C-suite ready strategic report.
- **Real-Time SSE Streaming**: Seamless Server-Sent Events architecture pushing live execution states to the Next.js frontend without WebSocket overhead.

## 🛠 Tech Stack

| Domain | Technologies |
| :--- | :--- |
| **Frontend** | Next.js 15 (App Router), React Query, Tailwind CSS v4, shadcn/ui, Recharts, Framer Motion |
| **Backend API** | FastAPI, Uvicorn, Async SQLAlchemy, SQLite, Server-Sent Events (SSE) |
| **ML Engine** | Polars, DuckDB, LightGBM, XGBoost, SHAP, Scikit-learn |
| **AI Agents** | LangGraph, LangChain, Google Gemini Pro (2.5 Flash) |

## ⚙️ System Workflow

1. **Dataset Upload**: User uploads a CSV and defines the target column.
2. **Profiling**: System extracts descriptive statistics and cardinality.
3. **Leakage Scan**: Identifies highly correlated features that might cheat the model.
4. **AI Strategy**: Gemini analyzes the profile and formulates a robust preprocessing plan.
5. **Model Race**: LightGBM and XGBoost are trained simultaneously on the data.
6. **Explainability**: SHAP mathematically reverse-engineers the winning model to determine feature importance.
7. **Executive Brief**: Gemini writes a final plain-English report explaining the results.

## ⚡ Installation & Local Setup

### 1. Clone the Repository
```bash
git clone https://github.com/SwathiG07/COGNIS.git
cd COGNIS
```

### 2. Backend Setup
```bash
cd backend
# Create and activate a virtual environment (using uv or standard venv)
python -m venv .venv
# Activate:
#   Windows: .venv\Scripts\activate
#   Mac/Linux: source .venv/bin/activate

# Install dependencies
pip install -e .

# Set up environment variables
cp ../.env.example .env
# Edit .env and add your GOOGLE_API_KEY

# Start FastAPI server
uv run uvicorn app.main:app --reload --port 8000
```

### 3. Frontend Setup
```bash
cd frontend
npm install
npm run dev
```
Navigate to `http://localhost:3000` to launch the Cognis OS.

## 📸 Screenshots

1. **The Live Pipeline**: Glowing timeline and live LLM terminal streaming execution states.
2. **The AI Consultation**: Dataset health scores and identified leakage risks.
3. **The Model Leaderboard**: Raw performance metrics across candidate models.
4. **SHAP Feature Importance**: What drives the model's decisions.
5. **The Executive Report**: LLM-synthesized business drivers and recommendations.

*(Note: Add screenshot images here prior to sharing portfolio)*

## 🌐 API Overview

Cognis exposes a clean, RESTful API under `/api/v1`:
- `POST /projects` - Initialize a new workspace
- `POST /datasets/upload` - Upload and parse CSV data
- `POST /pipelines` - Trigger the asynchronous LangGraph execution
- `GET /pipelines/{id}/stream` - Subscribe to the SSE event stream
- `GET /pipelines/{id}/results` - Fetch aggregated training and SHAP artifacts

Check `http://localhost:8000/docs` while the backend is running for full Swagger documentation.

## 🗺 Future Roadmap
- [ ] Integration with MLflow for long-term experiment tracking.
- [ ] Automated Feature Engineering (Deep Feature Synthesis).
- [ ] Support for Unsupervised Learning and Anomaly Detection.
- [ ] Exportable API endpoints for the winning models.

## 📄 License
This project is licensed under the MIT License - see the LICENSE file for details.
