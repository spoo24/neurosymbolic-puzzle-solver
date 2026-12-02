"""
pipeline.py

Concept: an LLM + solver agent with a self-correction loop, compared against
the LLM answering on its own.

Two approaches per puzzle:
  Baseline:      LLM reads the puzzle and answers directly (JSON).
  Neurosymbolic: LLM translates the puzzle into ASP -> clingo solves it.
                 If clingo reports a problem, the feedback goes back to the
                 LLM and it tries again (up to MAX_ATTEMPTS).

The retry loop only ever sees SOLVER feedback, never the correct answer.
Three kinds of feedback:
  error:  syntax or grounding error  -> "here is clingo's error message"
  unsat:  no solution exists         -> "your constraints contradict each other"
  many:   more than one solution     -> "a constraint is missing"
            (fair because every puzzle asks for a single answer)

Note what the loop CANNOT catch: a translation that is valid, has exactly one
solution, but encodes the wrong rule. That is why we score against the true
answer at the end, and why failure analysis matters.

Likely interview questions
  1. How do you design an agent's feedback loop? What signals does it get?
  2. How do you stop a retry loop from running forever or getting stuck?
  3. Why temperature 0 here?
  4. How would you evaluate this system fairly against a baseline?
  5. What failure would worry you most in production, and how would you detect it?
"""

import json
import re

from openai import OpenAI

from puzzles import PUZZLES
from solver import atoms_to_answer, solve
from dotenv import load_dotenv


load_dotenv()  # loads OPENAI_API_KEY from .env
client = OpenAI()  # reads OPENAI_API_KEY from the environment
MODEL = "gpt-4o-mini"
MAX_ATTEMPTS = 3

ASP_SYSTEM_PROMPT = """You translate logic puzzles into Answer Set Programming (ASP) code for the clingo solver.

How to encode clues:
- A FACT states something that is true. Use it for direct statements.
    Clue "Omar parks in spot 2"            ->  assign(omar, 2).
- A CONSTRAINT starts with ":-" and describes a situation that is NOT allowed.
  To encode a condition, write the situation that would BREAK the clue.
    Clue "Lena does not park in spot 1"    ->  :- assign(lena, 1).
    Clue "Theo parks higher than Lena"     ->  :- assign(theo, T), assign(lena, L), T <= L.
    Clue "Priya does not park next to Theo"->  :- assign(priya, P), assign(theo, T), |P - T| = 1.
- Inside a constraint, separate items with commas. Do not use ":" or ";" inside constraints.

Output rules:
- Output ONLY clingo code. No explanation.
- The answer must use the predicate assign(Entity, Value), with the entity first.
- Use lowercase constants for names. Use plain integers for numbers.
- End with: #show assign/2.

Full example.
Puzzle: "Lena, Omar, Priya and Theo each park in a different spot numbered 1 to 4.
Omar parks in spot 2. Lena does not park in spot 1. Theo parks in a higher-numbered
spot than Lena. Priya does not park next to Theo."
Answer:
person(lena; omar; priya; theo).
spot(1..4).
1 { assign(P, S) : spot(S) } 1 :- person(P).
1 { assign(P, S) : person(P) } 1 :- spot(S).
assign(omar, 2).
:- assign(lena, 1).
:- assign(theo, T), assign(lena, L), T <= L.
:- assign(priya, P), assign(theo, T), |P - T| = 1.
#show assign/2.
"""

BASELINE_SYSTEM_PROMPT = """Solve the logic puzzle. Reply with a JSON object mapping each
person/entity name (lowercase) to their value (lowercase string), and nothing else.

Full example.
Puzzle: "Lena, Omar, Priya and Theo each park in a different spot numbered 1 to 4.
Omar parks in spot 2. Lena does not park in spot 1. Theo parks in a higher-numbered
spot than Lena. Priya does not park next to Theo."
Answer:
{"lena": "3", "omar": "2", "priya": "1", "theo": "4"}
"""

def chat(messages):
    resp = client.chat.completions.create(model=MODEL, messages=messages, temperature=0)
    return resp.choices[0].message.content


def extract_code(text):
    """LLMs often wrap code in ``` fences even when told not to."""
    match = re.search(r"```(?:\w+)?\n(.*?)```", text, re.DOTALL)
    return match.group(1) if match else text


def normalise(answer):
    return {str(k).strip().lower(): str(v).strip().lower() for k, v in answer.items()}


def run_baseline(puzzle):
    raw = chat([
        {"role": "system", "content": BASELINE_SYSTEM_PROMPT},
        {"role": "user", "content": puzzle["text"]},
    ])
    try:
        return normalise(json.loads(extract_code(raw)))
    except (json.JSONDecodeError, AttributeError):
        return {}


def run_neurosymbolic(puzzle, verbose=False):
    messages = [
        {"role": "system", "content": ASP_SYSTEM_PROMPT},
        {"role": "user", "content": puzzle["text"]},
    ]
    history = []

    for attempt in range(1, MAX_ATTEMPTS + 1):
        code = extract_code(chat(messages))
        result = solve(code, max_models=2)  # 2 is enough to detect "not unique"
        n = len(result["models"])

        if result["status"] == "error":
            outcome = "error"
            feedback = "clingo reported an error:\n" + "\n".join(result["messages"]) + "\nFix the program."
        elif result["status"] == "unsat":
            outcome = "unsat"
            feedback = "The program has no solution, so some constraints contradict the puzzle. Fix the program."
        elif n > 1:
            outcome = "many"
            feedback = "The program has more than one solution, so a constraint from the puzzle is missing. Fix the program."
        else:
            outcome = "solved"

        history.append({"attempt": attempt, "outcome": outcome, "code": code})
        if verbose:
            print(f"\n--- attempt {attempt}: {outcome} ---\n{code.strip()}")

        if outcome == "solved":
            return normalise(atoms_to_answer(result["models"][0])), history

        messages += [
            {"role": "assistant", "content": code},
            {"role": "user", "content": feedback},
        ]

    return {}, history


if __name__ == "__main__":
    rows = []
    for p in PUZZLES:
        print(f"\n=== {p['id']} ({p['difficulty']}) ===")
        base = run_baseline(p)
        neuro, history = run_neurosymbolic(p, verbose=True)
        rows.append((p, base == p["answer"], neuro == p["answer"], len(history), history[-1]["outcome"]))
        print(f"\nbaseline answer:      {base}")
        print(f"neurosymbolic answer: {neuro}")
        print(f"correct answer:       {p['answer']}")

    print("\n=== Results ===")
    print(f"{'puzzle':<10}{'difficulty':<12}{'LLM only':<10}{'LLM+clingo':<12}{'attempts':<10}last outcome")
    for p, b_ok, n_ok, attempts, last in rows:
        print(f"{p['id']:<10}{p['difficulty']:<12}{str(b_ok):<10}{str(n_ok):<12}{attempts:<10}{last}")
    print(f"\nLLM only:   {sum(r[1] for r in rows)}/{len(rows)} correct")
    print(f"LLM+clingo: {sum(r[2] for r in rows)}/{len(rows)} correct")