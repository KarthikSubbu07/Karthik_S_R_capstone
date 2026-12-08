from pathlib import Path
import truststore
from dotenv import load_dotenv
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.mock_llm import LLMResponse, MockLLM, OpenAILLM
from src.agents.tools.base import Tool
from src.agents.raw_react import ReActAgent, build_agent


# llm = MockLLM(script=[LLMResponse.tool('calculate', expression='2+2'),


#                       LLMResponse.final('It is 4.')])
# m = [{'role': 'user', 'content': 'what is 2+2'}]
# r1 = llm.complete(m, []);  print('call 1 →', r1.kind, r1.tool_name, r1.tool_args)
# r2 = llm.complete(m, []);  print('call 2 →', r2.kind, r2.content)


agent = build_agent(offline=True, hardened=False)   # the raw loop, no defenses
r = agent.run('How many documents are there?')
print('Q:', r.question)
for s in r.steps:
    print(f'  {s.tool}({s.args}) → [{s.status}] {s.observation[:55]}')
print('A:', r.answer)
print('stop_reason:', r.stop_reason, '| iterations:', r.iterations)