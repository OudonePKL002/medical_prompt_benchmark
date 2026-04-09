import json
import time
from statistics import mean

from llama_cpp import Llama

from prompt_builder import load_prompt_template, build_prompt
from parser_utils import extract_answer

MODEL_PATH = "/Users/admin/Documents/models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
DATA_PATH = "data/medqa_test_200.json"
PROMPT_PATH = "prompts/zero_shot.txt"
OUTPUT_PATH = "data/results_zero_shot_10.json"

N_SAMPLES = 10
N_CTX = 4096
MAX_TOKENS = 128
TEMPERATURE = 0.0
TOP_P = 1.0
N_THREADS = 8

def load_data(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def main():
    data = load_data(DATA_PATH)[:N_SAMPLES]
    template = load_prompt_template(PROMPT_PATH)

    print("Loading model...")
    llm = Llama(
        model_path=MODEL_PATH,
        n_ctx=N_CTX,
        n_threads=N_THREADS,
        verbose=False,
    )

    results = []

    for i, sample in enumerate(data, 1):
        print(f"\n[{i}/{len(data)}] Running sample ID={sample['id']}")

        prompt = build_prompt(template, sample)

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

        raw_output = output["choices"][0]["text"].strip()
        predicted = extract_answer(raw_output)
        correct = predicted == sample["answer"]

        result = {
            "id": sample["id"],
            "question": sample["question"],
            "gold_answer": sample["answer"],
            "gold_answer_text": sample["answer_text"],
            "predicted_answer": predicted,
            "correct": correct,
            "latency_sec": round(latency, 4),
            "raw_output": raw_output,
            "meta_info": sample.get("meta_info", "")
        }
        results.append(result)

        print(f"Predicted: {predicted} | Gold: {sample['answer']} | Correct: {correct} | Latency: {latency:.2f}s")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    total = len(results)
    valid = sum(r["predicted_answer"] is not None for r in results)
    correct_n = sum(r["correct"] for r in results)
    accuracy = correct_n / total if total else 0.0
    format_error_rate = 1 - (valid / total) if total else 0.0
    avg_latency = mean(r["latency_sec"] for r in results) if results else 0.0

    print("\n=== SUMMARY ===")
    print(f"Total samples: {total}")
    print(f"Valid parsed answers: {valid}")
    print(f"Correct answers: {correct_n}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Format error rate: {format_error_rate:.4f}")
    print(f"Average latency: {avg_latency:.2f} sec")
    print(f"Saved results to: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()