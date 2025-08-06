from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import TextGenerationPipeline
import torch
import os
import argparse

from agent.reasoning import load_snapshot, format_input

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

def run_inference(question, snapshot_path="data/snapshot.json"):
    print("[INFO] Starting inference with gpt-oss-20b…")

    torch.cuda.empty_cache()
    print(f"[INFO] Free GPU memory before load: {torch.cuda.mem_get_info()}")

    model_id = "openai/gpt-oss-20b"

    # Load tokenizer (lightweight)
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # Load model with max safety
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype="auto",  # or "auto"
        # device_map="auto",
        # low_cpu_mem_usage=True
    )

    pipe = TextGenerationPipeline(
        model=model,
        tokenizer=tokenizer,
        # device=0  # assumes CUDA:0; Lightning should handle this
    )

    snapshot = load_snapshot(snapshot_path)
    prompt = format_input(snapshot, question)

    output = pipe(
        prompt,
        max_new_tokens=512,
        do_sample=True,
        temperature=0.3,
        top_p=0.9,
        return_full_text=False
    )

    torch.cuda.empty_cache()
    print(f"\n[OUTPUT]\n{output[0]['generated_text']}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question", type=str, help="Question for the agent")
    args = parser.parse_args()

    run_inference(args.question)
