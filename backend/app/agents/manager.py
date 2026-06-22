import json
import os
import re
from typing import Dict, Any

from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, ValidationError

from app.agents.prompts.consultation_prompt import CONSULTATION_PROMPT

class ManagerService:
    def __init__(self):
        # Assumes GOOGLE_API_KEY is set in environment
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0.2,
            max_retries=3
        )
        
    async def generate_dataset_consultation(self, profile_json: Dict[str, Any], leakage_json: Dict[str, Any], target_column: str) -> Dict[str, Any]:
        """
        Invokes Gemini to act as Principal Data Scientist and evaluate the dataset.
        """
        prompt = CONSULTATION_PROMPT.format(
            profile_json=json.dumps(profile_json, indent=2),
            leakage_json=json.dumps(leakage_json, indent=2),
            target_column=target_column
        )
        
        try:
            response = await self.llm.ainvoke(prompt)
            content = response.content
            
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
        except Exception as e:
            return {"error": f"LLM Invocation failed: {str(e)}"}

    async def generate_executive_summary(self, profile_json: Dict, leakage_json: Dict, consultation_json: Dict, metrics_json: Dict, shap_json: Dict, task_type: str) -> Dict[str, Any]:
        """
        Invokes Gemini to act as AI Strategy Consultant and synthesize the executive summary.
        """
        from app.agents.prompts.executive_summary_prompt import EXECUTIVE_SUMMARY_PROMPT
        
        # Extract just the global importance to keep prompt lean
        shap_importance = shap_json.get("global_importance", []) if shap_json else []
        
        prompt = EXECUTIVE_SUMMARY_PROMPT.format(
            profile_json=json.dumps(profile_json, indent=2)[:1000], # truncate to prevent context limits
            leakage_json=json.dumps(leakage_json, indent=2)[:1000],
            consultation_json=json.dumps(consultation_json, indent=2)[:1000],
            metrics_json=json.dumps(metrics_json, indent=2),
            shap_importance_json=json.dumps(shap_importance, indent=2),
            task_type=task_type
        )
        
        try:
            response = await self.llm.ainvoke(prompt)
            content = response.content
            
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
        except Exception as e:
            return {"error": f"Exec Summary Invocation failed: {str(e)}"}
