# https://github.com/langchain-ai/langgraph/blob/main/docs/docs/tutorials/rewoo/rewoo.ipynb

from agents.graph import app

task = "what is the exact hometown of the 2024 mens australian open winner"

for s in app.stream({"task": task}):
    print(s)
    print("---")

print(s["solve"]["result"])
