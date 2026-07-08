import subprocess
import sys
from pathlib import Path

PYTHON = Path(".\\venv\\Scripts\\python.exe")

STEPS = [
    {
        "name": "Generate Synthetic Dataset",
        "command": [str(PYTHON), "data_generator/generator.py"],
        "check": Path("data"),  # dataset folder
    },
    {
        "name": "Train Classifier",
        "command": [str(PYTHON), "classifier/train.py"],
        "check": Path("models/classifier.pth"),
    },
    {
        "name": "Prepare LayoutLM Dataset",
        "command": [str(PYTHON), "extractor/prepare_data.py"],
        "check": Path("data/ner/layoutlm_train.json"),
    },
    {
        "name": "Train LayoutLM",
        "command": [str(PYTHON), "extractor/train.py"],
        "check": Path("models/layoutlm_model"),
      
    },
]


def run_step(step):
    if step["check"].exists():
        print(f" {step['name']} already completed.")
        return

    print(f"\nRunning: {step['name']}")

    result = subprocess.run(step["command"])

    if result.returncode != 0:
        print(f"✗ Failed: {step['name']}")
        sys.exit(result.returncode)

    print(f" Finished: {step['name']}")


def main():
    for step in STEPS:
        run_step(step)

    print("\nAll initialization steps completed.")


if __name__ == "__main__":
    main()