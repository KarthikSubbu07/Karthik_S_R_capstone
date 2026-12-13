"""src/agents/raw_react.py — a ReAct agent in ~80 lines of raw Python.

ReAct = Reasoning + Acting in alternation. The loop:

    1. the LLM looks at the question + tools and returns a tool call OR a final answer
    2. if a tool call → run the tool, feed the observation back
    3. repeat, until a final answer OR max_iterations is hit

No framework. The max-iteration guard is non-negotiable — without it, one bad
model response can loop forever. Pass a DefensePolicy to harden every tool call
(retries, circuit breaker, permissioning, graceful degradation); leave it off to
see the bare loop.
"""

from __future__ import annotations

from typing import Any, Callable
from dataclasses import dataclass, field
import sys, os, json, re
from pathlib import Path

# Tool is defined in the cell above
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
print(PROJECT_ROOT)

from src.agents.tools.calculate import CalculateTool
from src.agents.tools.query_sql import QuerySqlTool
from src.agents.tools.search_web import SearchWebTool
from src.agents.tools.send_email import SendEmailTool
from src.agents.mock_llm import OpenAILLM, MockLLM


from src.agents.tools.base import Tool
from src.agents.defenses import DefensePolicy, TransientError, RateLimited, PermanentError

@dataclass
class Step:
    tool: str
    args: dict
    observation: str | None = None
    status: str = "ok"
    
@dataclass
class AgentResult:
    question: str
    answer: str
    steps: list[Step] = field(default_factory=list)
    iterations: int=0
    stop_reason: str = "final" ## Can be final or max iteratosn reached
    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "steps": [step.__dict__ for step in self.steps],
            "iterations": self.iterations,
            "stop_reason": self.stop_reason,
        }
    
SYSTEM = ("You are a helpful assistant that can call tools. Think about whether a "
          "tool is needed; call one if so, otherwise answer directly. Never invent "
          "tool results.")

class ReActAgent:
    def __init__(self, llm: Any, tools: list[Tool], max_iterations: int = 5, defenses: DefensePolicy | None = None):
        self.llm = llm
        self.by_name = {tool.name: tool for tool in tools}
        self.max_iterations = max_iterations
        self.defenses = defenses
        
    def _execute(self, name: str, args: dict) -> tuple[str, str]:
        tool = self.by_name.get(name)
        if tool is None:
            return f"[unknown tool '{name}']", "degraded"
        # PermanentError, RateLimited, TransientError are defined above
        
        def call() -> str:
            try:
                return tool.call(args or {})
            except (RateLimited, TransientError, PermanentError) as e:
                raise e
            except PermanentError:
                raise
            except Exception as e:
                raise PermanentError(f"unexpected error in tool '{name}': {e}")
            
        if self.defenses:
            return self.defenses.guard(name, call)
        return call(), "ok"                       # bare loop (no defenses)
    
    def run(self, question: str) -> AgentResult:
        result = AgentResult(question = question, answer = "")
        messages = [
            {
                "role": "system", 
                "content": SYSTEM
                },
            {
                "role": "user",
                "content": question
                }
            ]
        for i in range (self.max_iterations):
            result.iterations = i+1
            resp = self.llm.complete(messages, list(self.by_name.values()))
            if resp.kind == "final_answer":
                result.answer = resp.content or ""
                result.stop_reason = "final"
                return result
            
            ## Tool call
            name, args = resp.tool_name, resp.tool_args or {}
            obs, status = self._execute(name, args)
            result.steps.append(Step(tool=name, args=args, observation=obs, status=status))
            call_id = f"call_{i}"
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": 
                        [{
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(args)
                            }
                            
                        }]
                }
            )
            messages.append({"role": "tool", "tool_call_id": call_id, "content": obs})
        # Max Iteration gaurd if reached
        result.stop_reason = "max_iterations"
        result.answer = ("(stopped after the maximum number of steps — I couldn't reach a "
                        "final answer safely.)")
        return result
        
def default_tools(offline: bool = True) -> list[Tool]:
    return [SearchWebTool(offline=offline), QuerySqlTool(), CalculateTool(), SendEmailTool()]

def build_agent(offline: bool = True, use_llm: bool = False, 
                hardened: bool = True, max_iterations: int = 5) -> ReActAgent:
    tools = default_tools(offline=offline)
    if use_llm:
        print("This")
        llm = OpenAILLM()  # Replace with actual LLM initialization
    else:
        llm = MockLLM()  # Replace with actual mock LLM initialization
        
    policy = DefensePolicy() if hardened else None
    return ReActAgent(tools=tools, llm=llm, max_iterations=max_iterations, defenses=policy)
    