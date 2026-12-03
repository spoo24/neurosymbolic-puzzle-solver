"""
dataset.py

Loads the LogicalDeduction benchmark (from BIG-bench, as packaged by the
Logic-LM authors: https://github.com/teacherpeterpan/Logic-LLM, MIT licence).

Each puzzle describes 3, 5 or 7 objects in a fixed order (books on a shelf,
birds on a branch, golfers in a tournament, cars by age, fruits by price) and
asks a multiple-choice question.

Concept: why use a public benchmark instead of our own puzzles?
  1. Credibility: nobody can say we picked puzzles that suit our method.
  2. Comparability: Logic-LM reported results on this exact dev set.
  3. No tuning on the test set: our prompt example comes from the TRAIN split,
     we only evaluate on the DEV split.

Likely interview questions
  1. What is a train/dev/test split and why must the prompt examples come from
     a different split than the evaluation data?
  2. How would you pick a representative subset if running all 300 is too slow?
  3. What is data contamination, and could it affect this benchmark?
"""

import json

SIZE_WORDS = {"three": 3, "five": 5, "seven": 7}


def _object_count(context):
    for word, n in SIZE_WORDS.items():
        if f"set of {word} objects" in context:
            return n
    return None


def load_puzzles(path="data/logical_deduction_dev.json", per_size=5, objects=None):
    """
    Returns puzzles grouped fairly across difficulty levels.
    per_size: how many puzzles of each size (3, 5, 7 objects) to take.
              Use 0 to take all of them.
    objects:  only keep puzzles with this many objects (3, 5 or 7). None = all sizes.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    taken = {3: 0, 5: 0, 7: 0}
    puzzles = []
    for item in data:
        n = _object_count(item["context"])
        if n is None or (objects and n != objects) or (per_size and taken[n] >= per_size):
            continue
        taken[n] += 1
        puzzles.append({
            "id": item["id"],
            "n_objects": n,
            "text": item["context"] + "\n\n" + item["question"] + "\n" + "\n".join(item["options"]),
            "letters": [opt[0] for opt in item["options"]],
            "answer": item["answer"],
        })
    return puzzles


if __name__ == "__main__":
    puzzles = load_puzzles(per_size=0)
    print(f"Loaded {len(puzzles)} puzzles")
    for n in (3, 5, 7):
        print(f"  {n} objects: {sum(p['n_objects'] == n for p in puzzles)}")
    print("\nExample:\n" + puzzles[0]["text"])
    print("Answer:", puzzles[0]["answer"])