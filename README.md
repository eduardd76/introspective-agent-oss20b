# Introspective Network Agent – GPT-OSS-20B

This project demonstrates a meta-aware AI agent that can detect its own lack of knowledge in network scenarios.

## 🔧 Components

- Reasoning engine using `openai/gpt-oss-20b`
- Mock snapshot data (OSPF, routing)
- CLI interface (Gradio optional)
- Runs on Lightning AI (80GB GPU)

## ▶️ Run

```bash
pip install -r requirements.txt
python inference/run.py "Can R3 reach 10.10.10.0/24?"
