import json
from agent.prompts import system_prompt

def load_snapshot(path="data/snapshot.json"):
    with open(path) as f:
        return json.load(f)

def format_input(snapshot, question):
    context = f"Visible devices: {snapshot['visible_devices']}\n\n"
    for device, data in snapshot["snapshots"].items():
        context += f"Device {device}:\n"
        context += f" - OSPF Neighbors: {', '.join(data['ospf_neighbors'])}\n"
        context += f" - Routing Table: {', '.join(data['routing_table'])}\n\n"
    return f"{system_prompt}\n\n{context}Question: {question}\nAnswer:"
