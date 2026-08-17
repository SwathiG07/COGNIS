import asyncio
import os
from dotenv import load_dotenv

load_dotenv()

# We set GOOGLE_API_KEY from GEMINI_API_KEY just like the manager does
if "GEMINI_API_KEY" in os.environ:
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

from app.agents.manager import ManagerService

async def main():
    print("Testing LLM connectivity...")
    manager = ManagerService()
    if not manager.llm:
        print("Failed to initialize LLM.")
        return
        
    print("LLM Initialized. Invoking generate_executive_summary...")
    
    # Dummy data
    res = await manager.generate_executive_summary(
        data_quality_json={"missing_values": 0},
        preprocessing_json={"scaled": True},
        feature_engineering_json={"engineered": True},
        baseline_metrics_json={"accuracy": 0.5},
        optimized_metrics_json={"accuracy": 0.8},
        shap_json={"global_importance": [{"feature": "age", "importance": 0.9}]},
        task_type="classification"
    )
    
    print("RESULT:")
    print(res)

if __name__ == "__main__":
    asyncio.run(main())
