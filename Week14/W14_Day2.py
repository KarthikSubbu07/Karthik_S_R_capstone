from pathlib import Path
import truststore
from dotenv import load_dotenv
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.mock_llm import LLMResponse, MockLLM, OpenAILLM
from src.agents.tools.base import Tool
from src.agents.raw_react import ReActAgent, build_agent
from src.agents.defenses import *


# # transient → retry succeeds after two 429s
# attempts = {'n': 0}
# def flaky():
#     attempts['n'] += 1
#     if attempts['n'] <= 2: raise RateLimited('429')
#     return f"ok on attempt {attempts['n']}"
# print('retry     →', retry_with_backoff(flaky, attempts=3, sleep=lambda _: None))

# # permanent → fast-fail (never retried)
# def permanent(): 
#     raise PermanentError('bad schema')
# try: 
#     retry_with_backoff(permanent, attempts=3, sleep=lambda _: None)
# except PermanentError as e: 
#     print('fast-fail →', e, '(not retried)')

# # cascading → the circuit breaker opens after fail_max failures
# cb = CircuitBreaker(fail_max=3, reset_timeout=30, now=lambda: 0.0)
# def always_slow(): raise TimeoutError('slow')
# for _ in range(3):
#     try: cb.call(always_slow)
#     except Exception: pass
# print('breaker   → state =', cb.state)
# try: cb.call(lambda: 'ok')
# except CircuitOpen as e: print('            next call short-circuited:', e)

# # adversarial → permissioning blocks a side-effecting tool
# pol = DefensePolicy(sleep=lambda _: None)
# obs, status = pol.guard('send_email', lambda: '(sent!)')
# print('permission→', status, '|', obs)

# print('classify  →', classify(RateLimited()), '/', classify(PermanentError()))


hardened = build_agent(offline=False, hardened=True, use_llm=True)   # DefensePolicy wired in
r = hardened.run('How many documents are there?')
for s in r.steps:
    print(f'  {s.tool} → [{s.status}] {s.observation[:55]}')
print('A:', r.answer)