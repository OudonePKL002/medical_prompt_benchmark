import json
import time
from pathlib import Path

from llama_cpp import Llama
from prompt_builder import load_prompt_template, build_prompt
from parser_utils import extract_answer

MODEL_PATH = "/Users/admin/Documents/models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
DATA_PATH = "data/medqa_test_200.json"
PROMPT_PATH = "prompts/zero_shot.txt"

N_CTX = 4096
MAX_TOKENS = 128
TEMPERATURE = 0.0
TOP_P = 1.0
N_THREADS = 8

def load_one_sample(data_path):
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data[0]

def main():
    print("Loading model...")
    llm = Llama(
        model_path=MODEL_PATH,
        n_ctx=N_CTX,
        n_threads=N_THREADS,
        verbose=False,
    )

    sample = load_one_sample(DATA_PATH)
    template = load_prompt_template(PROMPT_PATH)
    prompt = build_prompt(template, sample)

    print("\n=== SAMPLE QUESTION ===")
    print(sample["question"])
    print("\n=== GROUND TRUTH ===")
    print(sample["answer"], "-", sample["answer_text"])

    print("\nGenerating output...")
    start = time.time()

    output = llm(
        prompt,
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        echo=False,
        stop=["Question:"]
    )

    latency = time.time() - start
    response_text = output["choices"][0]["text"].strip()

    print("\n=== MODEL OUTPUT ===")
    print(response_text)

    predicted_answer = extract_answer(response_text)

    print("\n=== PARSED ANSWER ===")
    print(predicted_answer)

    print("\n=== CORRECT? ===")
    print(predicted_answer == sample["answer"])

    print("\n=== LATENCY ===")
    print(f"{latency:.2f} seconds")

if __name__ == "__main__":
    main()