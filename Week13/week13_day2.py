"""scripts/tool_clinic.py — the W13 tool-design clinic (hands-on drill).

Tool design is ~80% of agent reliability, and most selection failures come from
badly-designed tools. This drill gives you six broken tool definitions, each
violating one of the four principles. For each: read it, decide which principle
it breaks, and check yourself. A built-in linter checks any tool against all four
principles — run it on the good reference tools and on your own rewrites.

    python3 scripts/tool_clinic.py list                 # the six broken tools
    python3 scripts/tool_clinic.py run C1               # show C1's definition
    python3 scripts/tool_clinic.py grade C1 naming      # check the principle
    python3 scripts/tool_clinic.py lint good            # lint the 3 real tools (all pass)
    python3 scripts/tool_clinic.py lint C1              # lint a broken tool (see the failure)
    python3 scripts/tool_clinic.py run-all             # used by smoke_test
    python3 scripts/tool_clinic.py answers             # answer key (instructors)

The four principles: NAMING · SCHEMA · DESCRIPTION · IDEMPOTENCY.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
import truststore
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.selection_accuracy import evaluate_selection, format_table, load_set
from src.agents.tools.calculate import CalculateTool
from src.agents.three_tool_agent import build_agent, default_tools
from src.agents.tools.search_web import SearchWebTool
from src.agents.tools.query_sql import QuerySqlTool
from src.agents.tools.calculate import CalculateTool
load_dotenv()
truststore.inject_into_ssl()

PRINCIPLES = ("naming", "schema", "description", "idempotency")

_VERBS = {"search", "query", "calculate", "compute", "get", "fetch", "list", "find",
          "lookup", "count", "create", "update", "delete", "send", "check", "read",
          "summarize", "translate", "convert", "resolve", "retrieve"}
_VAGUE = {"data", "handle", "do", "run", "process", "tool", "thing", "stuff", "manage",
          "info", "helper", "action", "execute"}
_CUES = ("use this", "use it", "use when", "only use", "returns", "do not use",
         "call this", "use only")
_OVERBROAD = ("any information", "anything the user", "all questions", "any question",
              "everything", "whatever the user")

agent = build_agent(offline=True)
result = evaluate_selection(agent, load_set())
print(format_table(result))