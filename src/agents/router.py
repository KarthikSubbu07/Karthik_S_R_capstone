"""src/agents/router.py — deciding which tool to call.

The router is the "brain" of the agent: given a question and the available tools,
it returns either a TOOL CALL (name + arguments) or a FINAL ANSWER.

Two implementations:

  LLMRouter  — the real thing: OpenAI function calling picks the tool. Needs
               OPENAI_API_KEY + network.
  StubRouter — a deterministic, offline stand-in that routes by keyword. It exists
               so the agent loop, the tool-selection harness, and the tests all run
               with no API key. It is NOT how you'd route in production — it's a
               test double for the *mechanics*.

A router returns a Decision: either .tool_call = (name, args) or .final = "answer".
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
import sys
from pathlib import Path

# Tool is defined in the cell above
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from tools.base import Tool

from tools.base import Tool
import json

@dataclass
class Decision:
    tool_call: tuple[str, dict] | None = None
    final: str | None = None
    
class StubRouter:
    """Routes by keyword; one tool call, then a final answer synthesised from the
    observation. Deterministic — same question always routes the same way."""

    def route(self, question: str, tools: list[Tool], history: list[dict]) -> Decision:
        # If a tool has already run this turn, produce the final answer.
        if any(m.get("role") == "tool" for m in history):
            obs = next(m["content"] for m in reversed(history) if m.get("role") == "tool")
            return Decision(final=f"Based on the tool result: {obs}")

        q = question.lower()
        names = {t.name for t in tools}

        # 1) arithmetic → calculate
        if "calculate" in names and re.search(r"\d\s*[-+*/%]\s*\d|percent|%|how much is", q):
            expr = self._extract_expr(question)
            return Decision(tool_call=("calculate", {"expression": expr}))

        # 2) metadata about the documents → query_sql
        sql_signals = ("how many document", "how many doc", "number of document", "which department",
                       "what version", "latest version", "list the", "count", "how many hr",
                       "how many it", "how many finance", "updated", "chunk", "doc_type", "document type")
        if "query_sql" in names and any(s in q for s in sql_signals):
            return Decision(tool_call=("query_sql", {"sql": self._canned_sql(q),
                                                     "purpose": "answer a metadata question"}))

        # 3) external / current info → search_web
        web_signals = ("latest", "current", "today", "news", "price", "release", "who won",
                       "weather", "stock", "recent", "2026", "trending", "announced")
        if "search_web" in names and any(s in q for s in web_signals):
            return Decision(tool_call=("search_web", {"query": question, "max_results": 3}))

        # default fallback: search_web if present, else the first tool
        if "search_web" in names:
            return Decision(tool_call=("search_web", {"query": question, "max_results": 3}))
        first = tools[0]
        return Decision(tool_call=(first.name, {}))

    @staticmethod
    def _extract_expr(question: str) -> str:
        m = re.search(r"[0-9][0-9\.\s\+\-\*/%\(\)]*[0-9\)]", question)
        return (m.group(0).strip() if m else "0")

    @staticmethod
    def _canned_sql(q: str) -> str:
        # A safe SELECT that satisfies the metadata question type (selection harness
        # only checks the tool choice, not the exact SQL).
        for dept in ("hr", "it", "finance"):
            if dept in q:
                return ("SELECT COUNT(*) AS n FROM document_metadata "
                        f"WHERE department = '{dept.upper() if dept != 'it' else 'IT'}'")
        if "version" in q:
            return "SELECT source, title, version FROM document_metadata ORDER BY source"
        return "SELECT COUNT(*) AS total_documents FROM document_metadata"


### Open AI Routing function
class LLMRouter:
    def __init__(self, model:str = "gpt-5-mini"):
        from openai import OpenAI
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
        self.model = model
        self.system = ("""You are a helpful assistant with tools. Use a tool when it can 
                       answer the question; otherwise answer directly. Prefer internal 
                       tools over web search when they suffice.  But if the internal tools are not enough use web search.""")
        
    def route(self, question: str, tools: list[Tool], history: list[dict]) -> Decision:
        messages = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": question},
            *history
        ]
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=[t.openai_schema() for t in tools],
            tool_choice="auto"
        )
        msg = resp.choices[0].message
        print(msg)
        
        if msg.tool_calls:
            call = msg.tool_calls[0]
            args = json.loads(call.function.arguments or "{}")
            return Decision(tool_call=(call.function.name, args))
        
        return Decision(final=msg.content or "")