import json
import time
from statistics import mean
from pathlib import Path

from llama_cpp import Llama

from prompt_builder import load_prompt_template, build_prompt
from parser_utils import extract_answer

MODEL_PATH = "/Users/admin/Documents/models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
DATA_PATH = "data/medqa_test_200.json"
RESULTS_DIR = "data"

N_SAMPLES = 100
N_CTX = 4096
MAX_TOKENS = 12
TEMPERATURE = 0.0
TOP_P = 1.0
N_THREADS = 8

STRATEGIES = {
    "zero_shot": "prompts/zero_shot.txt",
    "structured": "prompts/structured.txt",
    "few_shot": "prompts/few_shot.txt",
    "safety": "prompts/safety.txt",
}

SYSTEM_PROMPT = (
    "You are a medical multiple-choice question answering assistant. "
    "Return only the requested final answer format. "
    "Do not repeat the question. Do not add extra commentary unless explicitly requested."
)

def load_data(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def run_chat_completion(llm, user_prompt: str) -> str:
    output = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        stop=["\n\n", "Explanation:", "Confidence:", "Question:"],
    )
    return output["choices"][0]["message"]["content"].strip()

def summarize_results(results, strategy_name, output_path):
    total = len(results)
    valid = sum(r["predicted_answer"] is not None for r in results)
    correct_n = sum(r["correct"] for r in results)
    accuracy = correct_n / total if total else 0.0
    format_error_rate = 1 - (valid / total) if total else 0.0
    avg_latency = mean(r["latency_sec"] for r in results) if results else 0.0

    return {
        "strategy": strategy_name,
        "total_samples": total,
        "valid_answers": valid,
        "correct_answers": correct_n,
        "accuracy": round(accuracy, 4),
        "format_error_rate": round(format_error_rate, 4),
        "avg_latency_sec": round(avg_latency, 4),
        "output_path": output_path,
    }

def run_strategy(llm, data, strategy_name, prompt_path):
    template = load_prompt_template(prompt_path)
    results = []

    print(f"\n========== RUNNING: {strategy_name} ==========")

    for i, sample in enumerate(data, 1):
        print(f"[{i}/{len(data)}] Sample ID={sample['id']}")

        prompt = build_prompt(template, sample)

        start = time.time()
        raw_output = run_chat_completion(llm, prompt)
        latency = time.time() - start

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
            "meta_info": sample.get("meta_info", ""),
        }
        results.append(result)

        print(
            f"Predicted: {predicted} | "
            f"Gold: {sample['answer']} | "
            f"Correct: {correct} | "
            f"Latency: {latency:.2f}s"
        )

    output_path = f"{RESULTS_DIR}/results_{strategy_name}_{len(data)}.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    return summarize_results(results, strategy_name, output_path)

def main():
    Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)

    data = load_data(DATA_PATH)[:N_SAMPLES]

    print("Loading model once for all strategies...")
    llm = Llama(
        model_path=MODEL_PATH,
        n_ctx=N_CTX,
        n_threads=N_THREADS,
        verbose=False,
    )

    all_summaries = []

    for strategy_name, prompt_path in STRATEGIES.items():
        summary = run_strategy(llm, data, strategy_name, prompt_path)
        all_summaries.append(summary)

    summary_path = f"{RESULTS_DIR}/summary_all_strategies_{N_SAMPLES}.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, ensure_ascii=False, indent=2)

    print("\n========== FINAL SUMMARY ==========")
    for s in all_summaries:
        print(
            f"{s['strategy']}: "
            f"accuracy={s['accuracy']:.4f}, "
            f"format_error_rate={s['format_error_rate']:.4f}, "
            f"avg_latency={s['avg_latency_sec']:.2f}s"
        )

    print(f"\nSaved overall summary to: {summary_path}")

if __name__ == "__main__":
    main()