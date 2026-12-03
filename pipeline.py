"""
pipeline.py

Concept: compare three ways of answering logic puzzles on the LogicalDeduction
benchmark.

  1. LLM, answer only:      the model replies with the option letter directly.
  2. LLM, chain-of-thought: the model reasons step by step, then answers.
                            This is the strongest "LLM on its own" baseline.
  3. LLM + clingo:          the model translates the puzzle AND every option
                            into ASP. clingo works out which option must be
                            true. On problems, solver feedback goes back to the
                            model (up to MAX_ATTEMPTS).

All three get the SAME worked example (taken from the train split), so the only
difference is how the answer is produced.

How the solver picks the answer
  The program defines option(a), option(b), ... as consequences of the
  ordering. clingo runs in cautious mode: it returns the options that are true
  in EVERY valid ordering. Exactly one such option means the puzzle is solved.

Feedback cases (neutral: they describe the symptom, they do not guess the cause)
  error:        clingo's error message, plus a hint for "unsafe variables"
  unsat:        no ordering satisfies the rules
  undetermined: valid orderings disagree on the answer
  multiple:     more than one option is true

Likely interview questions
  1. Why is chain-of-thought a fairer baseline than answer-only?
  2. Why should feedback describe symptoms rather than guess causes?
  3. What does cautious reasoning give you that "take the first answer set" does not?
  4. How do you keep an evaluation fair when one method gets retries and the others do not?
"""

import argparse
import os
import re
from collections import defaultdict

from dotenv import load_dotenv

load_dotenv()  # loads OPENAI_API_KEY from .env

from openai import OpenAI, RateLimitError

from dataset import load_puzzles
from solver import solve_cautious

# Provider is configured in .env, so switching OpenAI / Groq / Gemini needs no code change.
client = OpenAI(
    api_key=os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY"),
    base_url=os.environ.get("LLM_BASE_URL"),  # None means OpenAI
    max_retries=8,                            # free tiers rate-limit; wait and retry on 429
)
MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")
MAX_ATTEMPTS = 3

# Worked example from the TRAIN split (logical_deduction_1), never from dev.
EXAMPLE_PUZZLE = """In an antique car show, there are five vehicles: a hatchback, a bus, a convertible, a tractor, and a minivan. The tractor is older than the bus. The minivan is newer than the bus. The hatchback is the second-newest. The minivan is older than the convertible.

Which of the following is true?
A) The hatchback is the second-oldest.
B) The bus is the second-oldest.
C) The convertible is the second-oldest.
D) The tractor is the second-oldest.
E) The minivan is the second-oldest."""

EXAMPLE_ASP = """object(hatchback; bus; convertible; tractor; minivan).
position(1..5).
1 { pos(O, P) : position(P) } 1 :- object(O).
1 { pos(O, P) : object(O) } 1 :- position(P).
% position 1 = oldest, position 5 = newest
:- pos(tractor, T), pos(bus, B), T >= B.
:- pos(minivan, M), pos(bus, B), M <= B.
pos(hatchback, 4).
:- pos(minivan, M), pos(convertible, C), M >= C.
option(a) :- pos(hatchback, 2).
option(b) :- pos(bus, 2).
option(c) :- pos(convertible, 2).
option(d) :- pos(tractor, 2).
option(e) :- pos(minivan, 2).
#show option/1."""

ASP_SYSTEM_PROMPT = f"""You translate ordering puzzles into Answer Set Programming (ASP) code for the clingo solver.

Encoding:
- Use pos(Object, Position) with positions 1..N.
- Position 1 is the start of the natural order: leftmost, first place, oldest, cheapest.
  Position N is the end: rightmost, last place, newest, most expensive.
  Write a comment stating which direction you chose.
- A FACT states something true:  pos(hatchback, 4).
- A CONSTRAINT starts with ":-" and describes a situation that is NOT allowed.
  To encode a condition, write the situation that would BREAK the clue.
    "X is older than Y" (X before Y)   ->  :- pos(x, A), pos(y, B), A >= B.
- Inside a constraint, separate items with commas. Do not use ":" or ";" inside constraints.
- Translate every answer option into a rule: option(a) :- <what option A claims>.
- Use lowercase constants. Use plain integers for numbers.
- Output ONLY clingo code, ending with: #show option/1.

Example puzzle:
{EXAMPLE_PUZZLE}

Example answer:
{EXAMPLE_ASP}
"""

ANSWER_ONLY_PROMPT = f"""Solve the puzzle. Reply with only the letter of the correct option.

Example puzzle:
{EXAMPLE_PUZZLE}

Example answer:
B"""

COT_PROMPT = f"""Solve the puzzle. Think step by step, then finish with a final line of the form:
ANSWER: <letter>

Example puzzle:
{EXAMPLE_PUZZLE}

Example answer:
The hatchback is the second-newest, so it is in position 4 of 5 (1 = oldest).
The tractor is older than the bus, the bus is older than the minivan, and the minivan
is older than the convertible. That is four vehicles in a chain, filling the
remaining positions 1, 2, 3 and 5 in order: tractor 1, bus 2, minivan 3, convertible 5.
So the second-oldest is the bus.
ANSWER: B"""

UNSAFE_HINT = (
    "Hint: 'unsafe variables' means a variable is used in a comparison but is not "
    "bound by a positive pos(...) atom in the same rule. Bind every variable with "
    "pos(...) first, and do not use ':' or ';' inside constraints."
)


def chat(messages):
    resp = client.chat.completions.create(model=MODEL, messages=messages, temperature=0)
    return resp.choices[0].message.content


def extract_code(text):
    """LLMs often wrap code in ``` fences even when told not to."""
    match = re.search(r"```(?:\w+)?\n(.*?)```", text, re.DOTALL)
    return match.group(1) if match else text


def run_answer_only(puzzle):
    reply = chat([
        {"role": "system", "content": ANSWER_ONLY_PROMPT},
        {"role": "user", "content": puzzle["text"]},
    ])
    match = re.search(r"\b([A-G])\b", reply.strip())
    return match.group(1) if match else None


def run_cot(puzzle):
    reply = chat([
        {"role": "system", "content": COT_PROMPT},
        {"role": "user", "content": puzzle["text"]},
    ])
    match = re.search(r"ANSWER:\s*\(?([A-G])", reply)
    return match.group(1) if match else None


def run_neurosymbolic(puzzle, verbose=False):
    messages = [
        {"role": "system", "content": ASP_SYSTEM_PROMPT},
        {"role": "user", "content": puzzle["text"]},
    ]
    history = []

    for attempt in range(1, MAX_ATTEMPTS + 1):
        code = extract_code(chat(messages))
        result = solve_cautious(code)
        options = [a[len("option("):-1].upper() for a in result["atoms"] if a.startswith("option(")]

        if result["status"] == "error":
            outcome = "error"
            feedback = "clingo reported an error:\n" + "\n".join(result["messages"])
            if any("unsafe" in m for m in result["messages"]):
                feedback += "\n" + UNSAFE_HINT
            feedback += "\nFix the program."
        elif result["status"] == "unsat":
            outcome = "unsat"
            feedback = ("The program has no solution: no ordering satisfies all the rules. "
                        "Re-check every rule against its clue, including the direction of each comparison. "
                        "Fix the program.")
        elif len(options) == 0:
            outcome = "undetermined"
            feedback = ("The program allows several orderings that disagree on which option is true. "
                        "Re-check every rule against its clue: a clue may be missing or encoded incorrectly. "
                        "Fix the program.")
        elif len(options) > 1:
            outcome = "multiple"
            feedback = (f"Options {', '.join(options)} are all true in the program, but only one should be. "
                        "Re-check how each option is translated. Fix the program.")
        else:
            outcome = "solved"

        history.append({"attempt": attempt, "outcome": outcome, "code": code})
        if verbose:
            print(f"\n--- attempt {attempt}: {outcome} ---\n{code.strip()}")

        if outcome == "solved":
            return options[0], history

        messages += [
            {"role": "assistant", "content": code},
            {"role": "user", "content": feedback},
        ]

    return None, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-size", type=int, default=5,
                        help="puzzles per size (3, 5, 7 objects); 0 = all 300")
    parser.add_argument("--objects", type=int, choices=[3, 5, 7],
                        help="only run puzzles with this many objects")
    parser.add_argument("--skip", type=int, default=0,
                        help="skip the first N selected puzzles (to resume a batch run)")
    parser.add_argument("--limit", type=int, default=0,
                        help="run at most N puzzles after skipping; 0 = no limit")
    parser.add_argument("--verbose", action="store_true", help="print every ASP attempt")
    args = parser.parse_args()

    puzzles = load_puzzles(per_size=args.per_size, objects=args.objects)
    puzzles = puzzles[args.skip:]
    if args.limit:
        puzzles = puzzles[:args.limit]
    print(f"Running {len(puzzles)} puzzles with {MODEL} (skip={args.skip})\n")

    methods = ["answer_only", "cot", "llm_clingo"]
    correct = defaultdict(lambda: defaultdict(int))   # correct[method][n_objects]
    total = defaultdict(int)                          # total[n_objects]
    attempts_used = defaultdict(int)                  # attempts_used[k] = puzzles solved/stopped at attempt k
    final_outcomes = defaultdict(int)
    failures = []
    retried = []   # puzzles where the first ASP attempt was not solved

    for i, p in enumerate(puzzles, 1):
        try:
            preds = {
                "answer_only": run_answer_only(p),
                "cot": run_cot(p),
            }
            preds["llm_clingo"], history = run_neurosymbolic(p, verbose=args.verbose)
        except RateLimitError as e:
            # Usually the daily token cap. Keep what we have instead of crashing.
            print(f"\nStopped at puzzle {i}: rate limit not recovering after retries.")
            print(f"Resume later with: --skip {args.skip + i - 1}")
            print(f"({str(e)[:200]})")
            break

        total[p["n_objects"]] += 1
        for m in methods:
            correct[m][p["n_objects"]] += preds[m] == p["answer"]
        attempts_used[len(history)] += 1
        final_outcomes[history[-1]["outcome"]] += 1
        if preds["llm_clingo"] != p["answer"]:
            failures.append((p, preds["llm_clingo"], history))
        elif len(history) > 1:
            retried.append((p, history))

        marks = "  ".join(f"{m}={'Y' if preds[m] == p['answer'] else 'n'}" for m in methods)
        path = " -> ".join(h["outcome"] for h in history)
        print(f"[{i:>3}/{len(puzzles)}] {p['id']:<24} {p['n_objects']} objects  {marks}  (clingo: {path})")

    if not total:
        print("No puzzles completed.")
        return

    sizes = sorted(total)
    print(f"\n=== Accuracy ({sum(total.values())} puzzles completed) ===")
    print(f"{'method':<14}" + "".join(f"{str(n) + ' obj':>10}" for n in sizes) + f"{'overall':>10}")
    for m in methods:
        row = "".join(f"{correct[m][n] / total[n]:>10.0%}" for n in sizes)
        overall = sum(correct[m].values()) / sum(total.values())
        print(f"{m:<14}{row}{overall:>10.0%}")

    print("\n=== LLM + clingo: attempts needed ===")
    for k in sorted(attempts_used):
        print(f"  {k} attempt(s): {attempts_used[k]}")
    print("Final outcomes:", dict(final_outcomes))

    print(f"\n=== LLM + clingo: fixed by the retry loop ({len(retried)}) ===")
    for p, history in retried:
        print(f"\n{p['id']}: {' -> '.join(h['outcome'] for h in history)}")
        for h in history[:-1]:
            print(f"--- failed attempt {h['attempt']} ({h['outcome']}) ---")
            print(h["code"].strip())

    print(f"\n=== LLM + clingo failures ({len(failures)}) ===")
    for p, pred, history in failures:
        print(f"\n{p['id']}: predicted {pred}, correct {p['answer']}, "
              f"attempts {' -> '.join(h['outcome'] for h in history)}")
        print(history[-1]["code"].strip())


if __name__ == "__main__":
    main()