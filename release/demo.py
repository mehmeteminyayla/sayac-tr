"""Walk through the original Python executor with new illustrations. No model calls."""
from pathlib import Path
import json
from run_locked import execute

def main():
    examples = json.loads(Path(__file__).with_name("examples.json").read_text(encoding="utf-8"))
    for row in examples:
        actual = execute(row["text"], row["command"])
        if actual != row["expected"]:
            raise ValueError((row["name_en"], actual))
        print(f'\n{row["name_en"]}  /  {row["text"]}')
        print(row["translation"])
        print(f'{row["command"]}  →  {actual}  ·  {row["math_en"]}')
        print(row["why_en"])

if __name__ == "__main__":
    main()
