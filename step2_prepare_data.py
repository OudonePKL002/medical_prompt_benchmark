import json
from datasets import load_dataset

OUTPUT_PATH = "data/medqa_test_200.json"
SAMPLE_SIZE = 200
SEED = 42

def normalize_sample(example, sample_id):
    return {
        "id": sample_id,
        "question": example["question"].strip(),
        "options": {
            "A": example["options"]["A"].strip(),
            "B": example["options"]["B"].strip(),
            "C": example["options"]["C"].strip(),
            "D": example["options"]["D"].strip(),
        },
        "answer": example["answer_idx"].strip(),
        "answer_text": example["answer"].strip(),
        "meta_info": example.get("meta_info", "")
    }

def main():
    dataset = load_dataset("GBaker/MedQA-USMLE-4-options")

    test_split = dataset["test"].shuffle(seed=SEED)
    subset = test_split.select(range(SAMPLE_SIZE))

    normalized = []
    for i, example in enumerate(subset):
        normalized.append(normalize_sample(example, i + 1))

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(normalized, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(normalized)} samples to {OUTPUT_PATH}")
    print("\nFirst normalized sample:\n")
    print(json.dumps(normalized[0], ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()