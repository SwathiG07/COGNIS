# Cognis Architecture Documentation

## 1. High-Level System Architecture

Cognis operates as a decoupled full-stack application, leveraging a modern React frontend and a heavy-compute Python backend orchestration layer.

```mermaid
graph TD
    Client[Next.js Client UI] -->|HTTP POST| Gateway[FastAPI Gateway]
    Client -.->|SSE Stream| Gateway
    Gateway --> Database[(SQLite Database)]
    Gateway --> Orchestrator[LangGraph Orchestrator]
    Orchestrator --> Gemini[Google Gemini API]
    Orchestrator --> ML[Machine Learning Engine]
    
    subgraph Frontend [Frontend Tier]
        Client
    end
    
    subgraph Backend [Backend Tier]
        Gateway
        Orchestrator
        ML
        Database
    end
```

## 2. Frontend Architecture
Built with **Next.js 15 (App Router)** and **shadcn/ui**.
- **State Management**: Uses `@tanstack/react-query` for API caching and state synchronization.
- **Real-Time Streaming**: Custom `EventSource` implementation to consume Server-Sent Events (SSE) from the backend, providing zero-latency pipeline updates without the overhead of WebSockets.
- **Data Visualization**: Recharts and Framer Motion are used to render complex ML evaluation metrics and SHAP explainability charts seamlessly.

## 3. Backend Architecture
Built with **FastAPI** for extreme I/O performance and async capabilities.
- **Event-Driven Database**: `aiosqlite` with `SQLAlchemy` async engines manages state. Every pipeline node triggers an event row insertion.
- **Background Tasks**: Machine learning training and data profiling operate in `starlette` threadpools to prevent blocking the async event loop, ensuring the SSE stream never stutters.

## 4. LangGraph Autonomous Pipeline

The core intelligence of Cognis is a directed acyclic graph (DAG) managed by LangGraph. It passes a shared `CognisState` dictionary between discrete AI and ML nodes.

```mermaid
stateDiagram-v2
    [*] --> ProfilerNode
    ProfilerNode --> LeakageNode
    LeakageNode --> ConsultationNode
    ConsultationNode --> TrainingNode
    TrainingNode --> EvaluationNode
    EvaluationNode --> ExplainerNode
    ExplainerNode --> SummaryNode
    SummaryNode --> [*]
```

1. **Profiler**: Uses `polars` to generate descriptive statistics.
2. **Leakage**: Analyzes target column correlations.
3. **Consultation**: Prompts Gemini-2.5-Flash to strategize.
4. **Training**: Auto-detects task type (Binary/Multi-class/Regression) and trains LightGBM & XGBoost models.
5. **Evaluation**: Calculates AUC, F1, Accuracy, or RMSE.
6. **Explainer**: Runs `shap.TreeExplainer` to reverse-engineer model feature importance.
7. **Summary**: Gemini-2.5-Flash synthesizes a C-suite report.

## 5. Data Flow (Upload to Results)

```mermaid
sequenceDiagram
    participant User
    participant NextJS
    participant FastAPI
    participant LangGraph
    participant DB
    
    User->>NextJS: Uploads CSV & Target
    NextJS->>FastAPI: POST /api/v1/projects
    FastAPI->>DB: Create Project & Dataset
    FastAPI->>NextJS: 200 OK (project_id)
    
    NextJS->>FastAPI: POST /api/v1/pipelines
    FastAPI->>DB: Init Pipeline State
    FastAPI-->>LangGraph: Trigger async graph execution
    FastAPI->>NextJS: 200 OK (pipeline_id)
    
    NextJS->>FastAPI: GET /api/v1/pipelines/{id}/stream
    FastAPI-->>NextJS: SSE Connection Opened
    
    loop During Execution
        LangGraph->>DB: Insert Event
        DB-->>FastAPI: Yield Event
        FastAPI-->>NextJS: SSE Payload
    end
```
