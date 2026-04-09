from pathlib import Path

def load_prompt_template(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def build_prompt(template: str, sample: dict) -> str:
    return template.format(
        question=sample["question"],
        option_a=sample["options"]["A"],
        option_b=sample["options"]["B"],
        option_c=sample["options"]["C"],
        option_d=sample["options"]["D"],
    )

def main():
    sample = {
        "question": "Which vitamin deficiency is associated with night blindness?",
        "options": {
            "A": "Vitamin A",
            "B": "Vitamin C",
            "C": "Vitamin D",
            "D": "Vitamin K"
        }
    }

    template_path = Path("prompts/zero_shot.txt")
    template = load_prompt_template(template_path)
    prompt = build_prompt(template, sample)

    print(prompt)

if __name__ == "__main__":
    main()