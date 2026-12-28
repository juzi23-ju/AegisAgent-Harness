"""Minimal Agent + tool-call smoke test. Key from env only."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aegis_agent import AegisAgent
from aegis_agent.env import get_env

def add(a: int, b: int) -> str:
    return str(a + b)
add.tool_info = {"tool_name": "add", "tool_description": "Add two integers",
  "tool_params": [{"name": "a", "description": "first", "type": "integer", "required": True},
                  {"name": "b", "description": "second", "type": "integer", "required": True}]}

if __name__ == "__main__":
    key = get_env("AEGIS_API_KEY") or os.environ.get("BAILIAN_API_KEY")
    if not key:
        print("SKIP: no AEGIS_API_KEY/BAILIAN_API_KEY in environment"); raise SystemExit(2)
    agent = AegisAgent(model=get_env("AEGIS_MODEL", "deepseek-v4.1-flash-1214"),
        api_key=key, base_url=get_env("AEGIS_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        tools=[add])
    print(agent.run("Use the add tool to compute 17+25, then answer with the result."))
