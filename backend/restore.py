import json
import os

transcript_path = r"C:\Users\SWATHI\.gemini\antigravity\brain\b110b585-a046-492b-9faa-71172c1e21e6\.system_generated\logs\transcript_full.jsonl"

targets = ["verify_realistic_data.py", "verify_advanced.py", "verify_data_leaks.py", "verify_task11.py", "verify.py"]
recovered = {}

try:
    with open(transcript_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data = json.loads(line)
                if data.get("type") == "PLANNER_RESPONSE":
                    tool_calls = data.get("tool_calls", [])
                    for tc in tool_calls:
                        if tc.get("name") in ["default_api:write_to_file"]:
                            args = tc.get("args", {})
                            target_file = args.get("TargetFile", "")
                            for t in targets:
                                if t in target_file:
                                    content = args.get("CodeContent", "")
                                    recovered[t] = content
            except json.JSONDecodeError:
                pass

    for t, content in recovered.items():
        with open(t, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"Restored {t}")

except Exception as e:
    print(f"Error: {e}")
