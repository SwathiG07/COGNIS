CONSULTATION_PROMPT = """
You are the Principal Data Scientist and AI Manager for Cognis.
Your task is to review the automated dataset profile and the advanced leakage report, and provide a comprehensive dataset consultation BEFORE any models are trained.

Dataset Profile:
{profile_json}

Leakage Report:
{leakage_json}

Target Column: {target_column}

Analyze the data quality, missing values, class imbalance, cardinality, and the critical leakage risks identified.
Provide a fully structured dataset consultation.

Output strictly as a JSON object matching this schema, without any markdown formatting or extra text:
{{
    "health_score": <int 0-100>,
    "health_grade": "<str A/B/C/D/F>",
    "findings": ["<str finding 1>", "<str finding 2>"],
    "recommendations": ["<str rec 1>", "<str rec 2>"],
    "expected_performance": {{"auc": "<str estimate>", "accuracy": "<str estimate>"}},
    "potential_risks": ["<str risk 1>", "<str risk 2>"],
    "suggested_model": "<str model name, e.g. LightGBM>",
    "summary": "<str high-level executive summary of the dataset health>"
}}
"""
