#!/usr/bin/env python3
"""scripts/selection_eval.py — tool-selection accuracy.

The W13 KPI. For each labelled question, run the agent and check whether it picked
the RIGHT tool for the job. Reports overall accuracy and a per-tool breakdown.

    python3 scripts/selection_eval.py            # offline (StubRouter), no keys needed
    python3 scripts/selection_eval.py --llm      # real OpenAI function calling (needs a key)

Aim for >= 80%. If you're below that with the real model, the fix is almost always
in your tool DESCRIPTIONS, not the loop — see docs/tool_design_principles.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


# build_agent is defined in the cells above

DATA = Path("data/tool_selection_set.jsonl")   # notebook: local file (written in setup)

def load_set(path: Path = DATA) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def evaluate_selection(agent, questions: list[dict]) -> dict:
    rows, correct = [], 0
    per_tool: dict[str, list[int]] = {}
    for q in questions:
        result = agent.run(q["question"])
        chosen = result["steps"][0]["tool"] if result["steps"] else None
        print("chosen tools", chosen)
        ok = chosen == q["expected_tool"]
        correct += int(ok)
        per_tool.setdefault(q["expected_tool"], [0,0])
        per_tool[q["expected_tool"]][0] += int(ok)
        per_tool[q["expected_tool"]][1] += 1
        print('per tool', per_tool)
        rows.append({"id": q["id"], "expected": q["expected_tool"], "chosen": chosen, "ok": ok})
    n = len(questions)
    return {
        "rows": rows,
        "n": n,
        "correct": correct,
        "accuracy": round(correct / n, 3) if n else 0,
        "per_tool": {k: round(v[0] / v[1], 3) for k, v in per_tool.items()}
    }
        
        

def format_table(result: dict) -> str:
    lines = ["", "  id        expected     chosen       ok", "  " + "-" * 44]
    for r in result["rows"]:
        lines.append(f"  {r['id']:<9} {r['expected']:<12} {r['chosen']:<12} "
                     f"{'✓' if r['ok'] else '✗'}")
    lines += ["  " + "-" * 44, "",
              f"  Tool-selection accuracy: {result['accuracy']}  "
              f"({result['correct']}/{result['n']})"]
    for tool, acc in result["per_tool"].items():
        lines.append(f"    {tool:<12} {acc}")
    lines.append("")
    return "\n".join(lines)


