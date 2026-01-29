from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import List, Dict, Any
import os
from openai import OpenAI
import traceback
import uuid

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Node(BaseModel):
    id: str
    type: str
    data: Dict[str, Any]

class Edge(BaseModel):
    source: str
    target: str

class Pipeline(BaseModel):
    nodes: List[Node]
    edges: List[Edge]

@app.get("/", response_class=HTMLResponse)
def read_root():
    return """
    <html>
      <body>
        <h2>🚀 AI Pipeline Engine Running</h2>
        <p>Status: <b style="color:green">OK</b></p>
      </body>
    </html>
    """

def is_dag(nodes: List[Node], edges: List[Edge]) -> bool:
    graph = {node.id: [] for node in nodes}
    for edge in edges:
        graph[edge.source].append(edge.target)

    visited = set()
    stack = set()

    def dfs(node):
        visited.add(node)
        stack.add(node)
        for neighbor in graph[node]:
            if neighbor not in visited:
                if dfs(neighbor):
                    return True
            elif neighbor in stack:
                return True
        stack.remove(node)
        return False

    for node in graph:
        if node not in visited:
            if dfs(node):
                return False
    return True


@app.post("/pipelines/parse")
def parse_pipeline(pipeline: Pipeline):
    return {
        "num_nodes": len(pipeline.nodes),
        "num_edges": len(pipeline.edges),
        "is_dag": is_dag(pipeline.nodes, pipeline.edges),
    }

# main task ends here -----


# OpenAI setup ( optional )

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=OPENAI_API_KEY)

# hugging face ai setup
# HF_API_KEY = os.getenv("HUGGINGFACE_API_KEY")

# Example: using a small free model like "gpt2"
# generator = pipeline(
#     "text-generation",
#     model="gpt2",
#     use_auth_token=HF_API_KEY,
# )


def topological_sort(nodes: List[Node], edges: List[Edge]) -> List[Node]:
    graph = {node.id: [] for node in nodes}
    in_degree = {node.id: 0 for node in nodes}
    for edge in edges:
        graph[edge.source].append(edge.target)
        in_degree[edge.target] += 1

    queue = [n for n in in_degree if in_degree[n] == 0]
    ordered = []

    while queue:
        node_id = queue.pop(0)
        ordered.append(node_id)
        for neighbor in graph[node_id]:
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)

    node_map = {node.id: node for node in nodes}
    return [node_map[nid] for nid in ordered]

def execute_llm_node(node: Node, prompt: str) -> str:
    """Call OpenAI LLM using node parameters."""
    response = client.chat.completions.create(
        model=node.data.get("model", "gpt-3.5-turbo"),
        messages=[{"role": "user", "content": prompt}],
        temperature=float(node.data.get("temperature", 0.7)),
        max_tokens=int(node.data.get("maxTokens", 256)),
    )
    return response.choices[0].message.content


@app.post("/pipelines/run")
def run_pipeline(payload: dict):
    pipeline_id = payload.get("pipeline_id")
    user_input = payload.get("input", "")

    pipeline = PIPELINES.get(pipeline_id)
    if not pipeline:
        raise HTTPException(status_code=404, detail="Pipeline not found")

    nodes = pipeline["nodes"]
    edges = pipeline["edges"]
    context = {}

    for node in nodes:
        try:
            if node["type"] == "customInput":
                context[node["id"]] = user_input

            elif node["type"] == "text":
                context[node["id"]] = node["data"]["text"]

            elif node["type"] == "llm":
                prompt = "\n".join(
                    context[e["source"]] for e in edges if e["target"] == node["id"]
                )

                try:
                    llm_node = Node(**node)
                    response = client.chat.completions.create(
                        model=llm_node.data.get("model", "gpt-3.5-turbo"),
                        messages=[{"role": "user", "content": prompt}],
                        temperature=float(llm_node.data.get("temperature", 0.7)),
                        max_tokens=int(llm_node.data.get("maxTokens", 256)),
                    )
                    context[node["id"]] = response.choices[0].message.content
                except Exception as e:
                    print("OpenAI API error:", e)
                    print(traceback.format_exc())
                    context[node["id"]] = f"AI Response (fallback) to: {prompt}"
            

            elif node["type"] == "customOutput":
                for e in edges:
                    if e["target"] == node["id"]:
                        return {"output": context.get(e["source"], "")}

        except Exception as e:
            print(f"Error processing node {node['id']}:", e)
            context[node["id"]] = f"Error processing node: {str(e)}"

    return {"message": "Pipeline executed", "context": context}

PIPELINES = {}

@app.post("/pipelines/deploy")
def deploy_pipeline(payload: dict):
    pipeline_id = str(uuid.uuid4())
    PIPELINES[pipeline_id] = payload
    return {"pipeline_id": pipeline_id, "status": "deployed"}
