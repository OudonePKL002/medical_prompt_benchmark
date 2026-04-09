from parser_utils import extract_answer

samples = [
    "Answer: B\nExplanation: ...",
    "Final Answer: C\nExplanation: ...",
    "B",
    "The correct answer is Answer: D",
    "Answer: A Explanation: Vitamin A deficiency causes night blindness.",
    "No clear answer here."
]

for i, text in enumerate(samples, 1):
    result = extract_answer(text)
    print(f"Sample {i}: {result}")