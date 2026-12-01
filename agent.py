"""
A tiny agent built from scratch, no LangChain or other frameworks.

The idea: an LLM + some tools + a loop.
  1. Send the task and the tool list to the model
  2. If the model asks to use a tool, run it and send the result back
  3. Repeat until the model gives a normal answer (or we hit MAX_STEPS)

Run:  python agent.py "what is 23 * 47 + 100?"
"""

import ast
import datetime
import operator
import os
import sys

from anthropic import Anthropic

client = Anthropic()  # reads ANTHROPIC_API_KEY from the environment
MODEL = os.getenv("AGENT_MODEL", "claude-sonnet-5-5")
MAX_STEPS = 8  # safety limit so a confused agent can't loop forever
NOTES_DIR = "notes"  # the agent may only read files inside this folder

SYSTEM = "You are a helpful assistant. Use the tools when they help. Keep answers short."


# ---------- tools ----------

# calculator: eval() is dangerous, so I walk the syntax tree and only allow maths
OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _eval_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("only basic arithmetic is allowed")


def calculator(expression):
    tree = ast.parse(expression, mode="eval")
    return str(_eval_node(tree.body))


def get_time():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M")


def read_note(filename):
    # basename() stops things like "../../secret.txt"
    path = os.path.join(NOTES_DIR, os.path.basename(filename))
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# the model only sees these descriptions, so write them clearly
TOOLS = [
    {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression like '23 * 47 + 100'.",
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    },
    {
        "name": "get_time",
        "description": "Get the current local date and time.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "read_note",
        "description": "Read a text file from the notes folder by filename.",
        "input_schema": {
            "type": "object",
            "properties": {"filename": {"type": "string"}},
            "required": ["filename"],
        },
    },
]

TOOL_FUNCS = {"calculator": calculator, "get_time": get_time, "read_note": read_note}


def run_tool(name, args):
    try:
        return TOOL_FUNCS[name](**args)
    except Exception as e:
        # send the error back to the model, it can often fix its own mistake
        return f"error: {e}"


# ---------- the agent loop ----------

def run_agent(task):
    messages = [{"role": "user", "content": task}]

    for step in range(MAX_STEPS):
        resp = client.messages.create(
            model=MODEL,
            max_tokens=1000,
            system=SYSTEM,
            tools=TOOLS,
            messages=messages,
        )
        messages.append({"role": "assistant", "content": resp.content})

        # no tool requested means the model is done
        if resp.stop_reason != "tool_use":
            return "".join(b.text for b in resp.content if b.type == "text")

        results = []
        for block in resp.content:
            if block.type == "tool_use":
                print(f"[step {step + 1}] {block.name}({block.input})")
                out = run_tool(block.name, block.input)
                print(f"           -> {out}")
                results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": out}
                )
        messages.append({"role": "user", "content": results})

    return "Stopped: hit the step limit without finishing."


if __name__ == "__main__":
    task = " ".join(sys.argv[1:]) or "What is 23 * 47 + 100, and what time is it?"
    print(run_agent(task))
