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
  truncated:    the reply was empty or cut off (no solver call; ask for the full program)

Cost: every API call reports the tokens it used, including a reasoning model's
hidden thinking tokens. The summary shows average tokens per puzzle per method,
because when accuracy is tied, cost is what separates the methods.

Pilot findings that shaped this version (puzzles 100-129, 7 objects):
  - the worked example only counted options from the start, so a small model
    translated "second-newest" as position 2 -> new example counts from the end
  - models wrote Prolog's =< instead of clingo's <= -> operators listed in prompt
  - empty/cut-off replies were mislabelled "undetermined" -> now "truncated"

v5 (fairness): v4 gave only the clingo pipeline a second chance. With a small
reasoning model most baseline errors were truncated replies, so part of clingo's
lead came from the retry, not the solver. Now every method retries a truncated
reply (up to MAX_ATTEMPTS), and the summary reports accuracy both on the first
attempt only and with retries, so the two effects can be told apart.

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

# Worked example from the TRAIN split (logical_deduction_47), never from dev.
# Chosen so that a clue counts from the START ("second-oldest") and the options
# count from the END ("second-newest"): the model sees both directions.
EXAMPLE_PUZZLE = """In an antique car show, there are five vehicles: a convertible, a truck, a bus, a sedan, and a motorcyle. The bus is newer than the truck. The truck is newer than the convertible. The sedan is the second-oldest. The motorcyle is newer than the bus.

Which of the following is true?
A) The convertible is the second-newest.
B) The truck is the second-newest.
C) The bus is the second-newest.
D) The sedan is the second-newest.
E) The motorcyle is the second-newest."""

EXAMPLE_ASP = """object(convertible; truck; bus; sedan; motorcyle).
position(1..5).
1 { pos(O, P) : position(P) } 1 :- object(O).
1 { pos(O, P) : object(O) } 1 :- position(P).
% position 1 = oldest, position 5 = newest
:- pos(bus, B), pos(truck, T), B <= T.
:- pos(truck, T), pos(convertible, C), T <= C.
pos(sedan, 2).
:- pos(motorcyle, M), pos(bus, B), M <= B.
% "second-newest" counts from the end: position 5 - 2 + 1 = 4
option(a) :- pos(convertible, 4).
option(b) :- pos(truck, 4).
option(c) :- pos(bus, 4).
option(d) :- pos(sedan, 4).
option(e) :- pos(motorcyle, 4).
#show option/1."""

EXAMPLE_ANSWER = "C"

ASP_SYSTEM_PROMPT = f"""You translate ordering puzzles into Answer Set Programming (ASP) code for the clingo solver.

Encoding:
- Use pos(Object, Position) with positions 1..N.
- Position 1 is the start of the natural order: leftmost, first place, oldest, cheapest.
  Position N is the end: rightmost, last place, newest, most expensive.
  Write a comment stating which direction you chose.
- Phrases that count from the END (k-th from the right, k-th newest, k-th most expensive,
  k-th to last) mean position N - k + 1. This applies to clues AND to answer options.
- A FACT states something true:  pos(sedan, 2).
- A CONSTRAINT starts with ":-" and describes a situation that is NOT allowed.
  To encode a condition, write the situation that would BREAK the clue.
    "X is newer than Y" (X after Y)   ->  :- pos(x, A), pos(y, B), A <= B.
- Comparison operators are <, <=, >, >=, =, != (never =<, that is Prolog, not clingo).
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
{EXAMPLE_ANSWER}"""

COT_PROMPT = f"""Solve the puzzle. Think step by step, then finish with a final line of the form:
ANSWER: <letter>

Example puzzle:
{EXAMPLE_PUZZLE}

Example answer:
Use positions 1 (oldest) to 5 (newest). The sedan is the second-oldest, so it is in position 2.
The convertible is older than the truck, the truck is older than the bus, and the bus is
older than the motorcyle. That is four vehicles in a chain, filling the remaining
positions 1, 3, 4 and 5 in order: convertible 1, truck 3, bus 4, motorcyle 5.
Second-newest counts from the end: position 5 - 2 + 1 = 4, which is the bus.
ANSWER: {EXAMPLE_ANSWER}"""

UNSAFE_HINT = (
    "Hint: 'unsafe variables' means a variable is used in a comparison but is not "
    "bound by a positive pos(...) atom in the same rule. Bind every variable with "
    "pos(...) first, and do not use ':' or ';' inside constraints."
)

TRUNCATED_FEEDBACK = (
    "Your previous reply was empty or was cut off before the program was complete. "
    "Reply with ONLY the complete clingo program, without explanation."
)


def chat(messages):
    """
    One API call. Returns (text, truncated, tokens).
      truncated: the reply was empty or cut off by the output length limit
                 (reasoning models can spend their whole budget thinking).
      tokens:    total tokens billed for the call, including hidden reasoning.
    """
    resp = client.chat.completions.create(model=MODEL, messages=messages, temperature=0)
    choice = resp.choices[0]
    text = choice.message.content or ""
    truncated = choice.finish_reason == "length" or not text.strip()
    tokens = resp.usage.total_tokens if resp.usage else 0
    return text, truncated, tokens


def extract_code(text):
    """LLMs often wrap code in ``` fences even when told not to."""
    match = re.search(r"```(?:\w+)?\n(.*?)```", text, re.DOTALL)
    return match.group(1) if match else text


BASELINE_TRUNCATED_FEEDBACK = {
    "answer_only": "Your previous reply was empty or was cut off. Reply with only the letter of the correct option.",
    "cot": ("Your previous reply was empty or was cut off before the final answer. "
            "Reason briefly, then finish with a final line of the form: ANSWER: <letter>"),
}


def run_baseline(method, puzzle):
    """
    Answer-only or chain-of-thought. If a reply is empty or cut off, the model is
    asked again (up to MAX_ATTEMPTS), exactly like the clingo pipeline. This keeps
    the comparison fair: every method gets the same chance to recover from truncation.

    Returns a dict: pred, first_pred (answer from attempt 1 only), tokens, truncations.
    """
    prompt = ANSWER_ONLY_PROMPT if method == "answer_only" else COT_PROMPT
    pattern = r"\b([A-G])\b" if method == "answer_only" else r"ANSWER:\s*\(?([A-G])"
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": puzzle["text"]},
    ]
    out = {"pred": None, "first_pred": None, "tokens": 0, "truncations": 0}

    for attempt in range(1, MAX_ATTEMPTS + 1):
        reply, truncated, tokens = chat(messages)
        out["tokens"] += tokens
        if truncated:
            out["truncations"] += 1
            messages += [
                {"role": "assistant", "content": reply or "(empty reply)"},
                {"role": "user", "content": BASELINE_TRUNCATED_FEEDBACK[method]},
            ]
            continue
        match = re.search(pattern, reply.strip() if method == "answer_only" else reply)
        out["pred"] = match.group(1) if match else None
        if attempt == 1:
            out["first_pred"] = out["pred"]
        break

    return out


def run_neurosymbolic(puzzle, verbose=False):
    """Returns (predicted letter or None, history, total tokens over all attempts)."""
    messages = [
        {"role": "system", "content": ASP_SYSTEM_PROMPT},
        {"role": "user", "content": puzzle["text"]},
    ]
    history = []
    total_tokens = 0

    for attempt in range(1, MAX_ATTEMPTS + 1):
        reply, truncated, tokens = chat(messages)
        total_tokens += tokens
        code = extract_code(reply)
        options = []

        if truncated:
            outcome = "truncated"
            feedback = TRUNCATED_FEEDBACK
        else:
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

        history.append({"attempt": attempt, "outcome": outcome, "code": code, "tokens": tokens})
        if verbose:
            print(f"\n--- attempt {attempt}: {outcome} ({tokens} tokens) ---\n{code.strip()}")

        if outcome == "solved":
            return options[0], history, total_tokens

        messages += [
            {"role": "assistant", "content": code or "(empty reply)"},
            {"role": "user", "content": feedback},
        ]

    return None, history, total_tokens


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
    print(f"Running {len(puzzles)} puzzles with {MODEL} (skip={args.skip})")
    print("Legend: Y/n = correct/wrong, * = one truncated reply on that puzzle\n")

    methods = ["answer_only", "cot", "llm_clingo"]
    correct = defaultdict(lambda: defaultdict(int))   # correct[method][n_objects]
    total = defaultdict(int)                          # total[n_objects]
    attempts_used = defaultdict(int)                  # attempts_used[k] = puzzles solved/stopped at attempt k
    final_outcomes = defaultdict(int)
    failures = []
    retried = []   # puzzles where the first ASP attempt was not solved
    tokens = defaultdict(int)       # tokens[method] summed over puzzles
    truncations = defaultdict(int)  # truncations[method] = replies cut off or empty
    first_correct = defaultdict(int)  # first_correct[method] = right on attempt 1, no retry needed

    for i, p in enumerate(puzzles, 1):
        try:
            ao = run_baseline("answer_only", p)
            cot = run_baseline("cot", p)
            ns_pred, history, ns_tokens = run_neurosymbolic(p, verbose=args.verbose)
        except RateLimitError as e:
            # Usually the daily token cap. Keep what we have instead of crashing.
            print(f"\nStopped at puzzle {i}: rate limit not recovering after retries.")
            print(f"Resume later with: --skip {args.skip + i - 1}")
            print(f"({str(e)[:200]})")
            break

        ns_first = ns_pred if history[0]["outcome"] == "solved" else None
        ns_trunc = sum(h["outcome"] == "truncated" for h in history)
        preds = {"answer_only": ao["pred"], "cot": cot["pred"], "llm_clingo": ns_pred}
        firsts = {"answer_only": ao["first_pred"], "cot": cot["first_pred"], "llm_clingo": ns_first}
        truncs = {"answer_only": ao["truncations"], "cot": cot["truncations"], "llm_clingo": ns_trunc}
        tokens["answer_only"] += ao["tokens"]
        tokens["cot"] += cot["tokens"]
        tokens["llm_clingo"] += ns_tokens
        for m in methods:
            truncations[m] += truncs[m]
            first_correct[m] += firsts[m] == p["answer"]

        total[p["n_objects"]] += 1
        for m in methods:
            correct[m][p["n_objects"]] += preds[m] == p["answer"]
        attempts_used[len(history)] += 1
        final_outcomes[history[-1]["outcome"]] += 1
        if preds["llm_clingo"] != p["answer"]:
            failures.append((p, preds["llm_clingo"], history))
        elif len(history) > 1:
            retried.append((p, history))

        # "*" after Y/n = one truncated reply for that method on this puzzle
        marks = "  ".join(f"{m}={'Y' if preds[m] == p['answer'] else 'n'}{'*' * truncs[m]:<3}" for m in methods)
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

    n_done = sum(total.values())
    print("\n=== First attempt vs with retries ===")
    print("(first attempt = no retry of any kind; separates the solver's effect from the retry's)")
    print(f"{'method':<14}{'first attempt':>16}{'with retries':>16}")
    for m in methods:
        print(f"{m:<14}{first_correct[m] / n_done:>16.0%}{sum(correct[m].values()) / n_done:>16.0%}")

    print("\n=== Cost ===")
    print(f"{'method':<14}{'avg tokens/puzzle':>20}{'truncated replies':>20}")
    for m in methods:
        print(f"{m:<14}{tokens[m] / n_done:>20,.0f}{truncations[m]:>20}")
    print("(llm_clingo counts tokens for all attempts; clingo itself costs no tokens)")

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