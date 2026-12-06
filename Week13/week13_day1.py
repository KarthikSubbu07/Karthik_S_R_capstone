# --- notebook setup (delivery glue only) -------------------------------------
# 1) ensure pydantic  2) write the offline data files the tools read.
# The agent runs offline by default (deterministic StubRouter + fixtures) — no
# OpenAI/Tavily key needed. The SQLite side-DB is built in the next cell.

import sys
from pathlib import Path
import truststore
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.tools.calculate import CalculateTool
from src.agents.three_tool_agent import build_agent
load_dotenv()
truststore.inject_into_ssl()


# try:
#     import pydantic  # noqa: F401
# except ImportError:
#     import subprocess, sys
#     subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pydantic"])

# calc = CalculateTool()
# print('name:', calc.name)
# print('params:', list(calc.parameters_schema().get('properties', {})))
# print('openai schema →', calc.openai_schema()['type'], calc.openai_schema()['function']['name'])
# print('anthropic schema keys →', list(calc.anthropic_schema().keys()))
# print('run "1350 * 0.18" →', calc.call({'expression': '1350 * 0.18'}))

agent = build_agent(offline=False)
# r = agent.run('How many HR documents are there?')
r = agent.run('What is the current weather in Chennai??')
print('Q:', r['question'])
for i, s in enumerate(r['steps'], 1):
    print(f"  step {i}: {s['tool']}({s['args']}) → {s['observation'][:70]}")
print('A:', r['answer'])
print('tool_used:', r['tool_used'])