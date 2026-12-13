"""src/agents/three_tool_agent.py — the agent loop.

The whole of "an agent" is this loop:

    decide (which tool?) → call it → observe the result → decide again → answer

That's it. The intelligence is in the router (which tool) and the tools (what they
do); the loop just runs the cycle until the router produces a final answer or we
hit a step budget. This is the raw loop, built by hand — no framework (LangGraph
arrives in a later week).

The agent is provider-agnostic: give it any router (LLMRouter for real OpenAI
function calling, or StubRouter for deterministic offline runs) and the three
tools.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
import sys
from pathlib import Path
from typing import Any

from pydantic import tools

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.agents import router
from tools.base import Tool
from agents.router import Decision, LLMRouter, StubRouter
from tools.search_web import SearchWebTool
from tools.query_sql import QuerySqlTool
from tools.calculate import CalculateTool

def default_tools(offline: bool = False) -> list[Tool]:
    return [SearchWebTool(offline=offline), QuerySqlTool(), CalculateTool()]

class Agent:
    def __init__(self, tools: list[Tool], router: Any):
        self.tools = tools
        self.router = router
        self.by_name = {t.name: t for t in tools}
        
    def run(self, question: str, max_steps: int = 3) -> dict:
        history: list[dict] = []
        steps: list[dict] =[]
        for i in range(max_steps):
            decision: Decision = self.router.route(question, self.tools, history)
            if decision.final is not None:
                return {
                "question": question,
                    "answer": decision.final,
                    "steps": steps,
                    "tool_used": steps[-1]["tool"] if steps else None,
                    "stopped": False,
                    "history": history
                }
            name, args = decision.tool_call
            tool = self.by_name.get(name)
            if tool is None:
                obs = f"error: unknown tool {name}"
            else:
                try:
                    obs = tool.call(**args)
                except Exception as e:
                    obs = f"{name} argument error: {e}"
            steps.append(
                {"tool" : name,
                 "args" : args,
                 "observation" : obs
                 }
            )
            call_id = f"call_{i}"
            history.append(
                {
                    "role" : "assistant",
                    "content": None,
                    "tool_calls" : [{
                        "id": call_id,
                        "type": "function",
                        "function":{
                            "name": name,
                            "arguments": json.dumps(args)
                        }
                    }]
                }
            )
        # Append the tool's response to the history
            history.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": obs
                }
        )
        return {
            "question": question,
            "answer": "(stopped: max steps reached)",
            "steps": steps,
            "tool_used": steps[-1]["tool"] if steps else None,
            "stopped": True,
            "history": history
        }

def build_agent(offline: bool = False, use_llm: bool = True) -> Agent:
    """3 tool agent - online"""
    tools = default_tools(offline=offline)
    if use_llm:
        pass
        return Agent(tools, LLMRouter())
    return Agent(tools=tools, router=StubRouter())
