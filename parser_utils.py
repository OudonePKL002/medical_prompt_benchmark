import re

def extract_answer(text: str):
    if not text:
        return None

    patterns = [
        r"Answer:\s*([ABCD])\b",
        r"Final Answer:\s*([ABCD])\b",
        r"correct answer is\s*([ABCD])\b",
        r"the answer is\s*([ABCD])\b",
        r"option\s*([ABCD])\b",
        r"choice\s*([ABCD])\b",
        r"^\s*([ABCD])[\.\)]?\s*$",
        r"^\s*([ABCD])[\.\)]\s",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        if match:
            return match.group(1).upper()

    return None