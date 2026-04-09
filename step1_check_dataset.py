from datasets import load_dataset

def main():
    dataset = load_dataset("GBaker/MedQA-USMLE-4-options")

    print("Dataset splits:")
    for split in dataset:
        print(split, len(dataset[split]))

    print("\nFirst sample from train split:")
    sample = dataset["train"][0]

    for k, v in sample.items():
        print(f"{k}: {v}")

if __name__ == "__main__":
    main()


    