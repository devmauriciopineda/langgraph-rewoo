import re

from agents.state import ReWOO
from core.config import settings
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from agents.tools import search
from agents.planner import planner
from agents.solver import solver

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", google_api_key=settings.google_api_key
)

regex_pattern = r"Plan:\s*(.+)\s*(#E\d+)\s*=\s*(\w+)\s*\[([^\]]+)\]"


def get_plan(state: ReWOO):
    task = state["task"]
    result = planner.invoke({"task": task})
    # Find all matches in the sample text
    matches = re.findall(regex_pattern, result.content)
    return {"steps": matches, "plan_string": result.content}


def _get_current_task(state: ReWOO):
    if "results" not in state or state["results"] is None:
        return 1
    if len(state["results"]) == len(state["steps"]):
        return None
    else:
        return len(state["results"]) + 1


def tool_execution(state: ReWOO):
    """Worker node that executes the tools of a given plan."""
    _step = _get_current_task(state)
    _, step_name, tool, tool_input = state["steps"][_step - 1]
    _results = (state["results"] or {}) if "results" in state else {}
    for k, v in _results.items():
        tool_input = tool_input.replace(k, v)
    if tool == "Google":
        # result = search.invoke(tool_input)  # Original
        # Input for Tavily should be less than 400 characters
        # Trim or use the answer by Tavily, instead of search results.
        result = search.invoke(tool_input[0:400])["answer"]
    elif tool == "LLM":
        result = model.invoke(tool_input)
    else:
        raise ValueError
    _results[step_name] = str(result)
    return {"results": _results}


def solve(state: ReWOO):
    print("NODE: Solve")
    plan = ""
    for _plan, step_name, tool, tool_input in state["steps"]:
        _results = (state["results"] or {}) if "results" in state else {}
        for k, v in _results.items():
            tool_input = tool_input.replace(k, v)
            step_name = step_name.replace(k, v)
        plan += f"Plan: {_plan}\n{step_name} = {tool}[{tool_input}]"
    result = solver.invoke({"plan": plan, "task": state["task"]})
    return {"result": result.content}


def _route(state):
    print("NODE: Route")
    _step = _get_current_task(state)
    if _step is None:
        # We have executed all tasks
        return "solve"
    else:
        # We are still executing tasks, loop back to the "tool" node
        return "tool"


graph = StateGraph(ReWOO)

graph.add_node("plan", get_plan)
graph.add_node("tool", tool_execution)
graph.add_node("solve", solve)

graph.add_edge(START, "plan")
graph.add_edge("plan", "tool")
# graph.add_conditional_edges("tool", _route) # Original
# To connect Solve Node to the graph:
graph.add_conditional_edges("tool", _route, ["solve", "tool"])
graph.add_edge("solve", END)


app = graph.compile()

app_graph = app.get_graph(xray=True).draw_mermaid_png()
with open("graph.png", "wb") as f:
    f.write(app_graph)
