
### `main.py` (optional hook for future UI/chain)


from inference.run import run_inference

if __name__ == "__main__":
    question = "Can R3 reach 10.10.10.0/24?"
    run_inference(question)
