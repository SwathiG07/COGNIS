import json
import os
import re
import asyncio
from typing import Dict, Any
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, ValidationError

from app.agents.prompts.consultation_prompt import CONSULTATION_PROMPT

class ManagerService:
    def __init__(self):
        # Assumes GOOGLE_API_KEY is set in environment
        try:
            # The environment has a stale GOOGLE_API_KEY, override it with GEMINI_API_KEY
            if "GEMINI_API_KEY" in os.environ:
                os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]
                
            self.llm = ChatGoogleGenerativeAI(
                model="gemini-flash-lite-latest",
                temperature=0.2,
                max_retries=3,
                timeout=60.0
            )
        except Exception as e:
            self.llm = None
            
    async def generate_dataset_consultation(self, profile_json: Dict[str, Any], leakage_json: Dict[str, Any], target_column: str) -> Dict[str, Any]:
        """
        Invokes Gemini to act as Principal Data Scientist and evaluate the dataset.
        """
        if not self.llm:
            return {
                "assessment": "AI Consultation unavailable (No API Key). Proceeding with default pipeline.",
                "recommended_actions": [],
                "warnings": ["LLM API Key missing or invalid."],
                "is_viable": True
            }
            
        prompt = CONSULTATION_PROMPT.format(
            profile_json=json.dumps(profile_json, indent=2),
            leakage_json=json.dumps(leakage_json, indent=2),
            target_column=target_column
        )
        
        try:
            response = await asyncio.wait_for(self.llm.ainvoke(prompt), timeout=60.0)
            content = response.content
            
            if isinstance(content, list):
                content = "".join([c.get("text", "") for c in content if isinstance(c, dict)])
            elif not isinstance(content, str):
                content = str(content)
                
            # Use regex to find the first JSON block or fallback to raw content
            json_match = re.search(r"```json\s*(.*?)\s*```", content, re.DOTALL)
            if json_match:
                content = json_match.group(1)
            else:
                # If no code block, maybe the whole thing is JSON
                content = content.strip()
                if content.startswith("```"):
                    content = content.strip("`").strip()
                
            parsed_json = json.loads(content)
            return parsed_json
            
        except json.JSONDecodeError as e:
            return {"error": f"Failed to parse LLM JSON response: {e}", "raw": response.content}
        except asyncio.TimeoutError:
            return {"error": "LLM Invocation timed out after 60 seconds."}
        except Exception as e:
            return {"error": f"LLM Invocation failed: {str(e)}"}

    async def generate_executive_summary(self, data_quality_json: Dict, preprocessing_json: Dict, feature_engineering_json: Dict, baseline_metrics_json: Dict, optimized_metrics_json: Dict, shap_json: Dict, task_type: str) -> Dict[str, Any]:
        """
        Invokes Gemini to act as AI Strategy Consultant and synthesize the executive summary.
        """
        if not self.llm:
            return {
                "executive_summary": "AI Executive Summary unavailable.",
                "key_findings": [],
                "business_impact": "Unknown without LLM."
            }
            
        from app.agents.prompts.executive_summary_prompt import EXECUTIVE_SUMMARY_PROMPT
        
        shap_importance = shap_json.get("global_importance", []) if shap_json else []
        
        prompt = EXECUTIVE_SUMMARY_PROMPT.format(
            data_quality_json=json.dumps(data_quality_json, indent=2)[:1000],
            preprocessing_json=json.dumps(preprocessing_json, indent=2)[:1500],
            feature_engineering_json=json.dumps(feature_engineering_json, indent=2)[:1000],
            baseline_metrics_json=json.dumps(baseline_metrics_json, indent=2),
            optimized_metrics_json=json.dumps(optimized_metrics_json, indent=2),
            shap_importance_json=json.dumps(shap_importance, indent=2),
            task_type=task_type
        )
        
        try:
            response = await asyncio.wait_for(self.llm.ainvoke(prompt), timeout=60.0)
            content = response.content
            
            if isinstance(content, list):
                content = "".join([c.get("text", "") for c in content if isinstance(c, dict)])
            elif not isinstance(content, str):
                content = str(content)
            
            json_match = re.search(r"```json\s*(.*?)\s*```", content, re.DOTALL)
            if json_match:
                content = json_match.group(1)
            else:
                content = content.strip()
                if content.startswith("```"):
                    content = content.strip("`").strip()
                
            parsed_json = json.loads(content)
            return parsed_json
            
        except json.JSONDecodeError as e:
            return {"error": f"Failed to parse Exec Summary JSON: {e}", "raw": response.content}
        except asyncio.TimeoutError:
            return {"error": "Exec Summary Invocation timed out after 60 seconds."}
        except Exception as e:
            return {"error": f"Exec Summary Invocation failed: {str(e)}"}
