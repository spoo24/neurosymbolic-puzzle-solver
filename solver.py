"""
solver.py

Concept: Answer Set Programming (ASP) and clingo.

ASP is declarative: you describe WHAT a valid solution looks like, not HOW to
find it. clingo then searches for every "answer set" (a consistent set of facts)
that satisfies your rules.

Three building blocks cover most puzzles:
  1. Facts           person(asha; ben).            "these things exist"
  2. Choice rules    1 { assign(P, X) : pet(X) } 1 :- person(P).
                     "each person gets exactly one pet"
  3. Constraints     :- assign(asha, cat).
                     "throw away any solution where Asha has the cat"

clingo works in two phases:
  Grounding: replace variables with every concrete value (P becomes asha, ben, ...)
  Solving:   a SAT-style search over the grounded program

Why pair this with an LLM?
  LLMs are good at reading messy natural language but unreliable at strict
  constraint reasoning. Solvers are exact but need formal input. So the LLM
  translates, the solver reasons. This is called neurosymbolic AI.

Likely interview questions
  1. What is the difference between declarative and imperative programming?
  2. Why would you hand reasoning to a solver instead of trusting the LLM?
  3. What happens if the LLM's translation is wrong but still valid ASP?
     (The solver will confidently solve the WRONG problem. Syntax errors are
     easy to catch; semantic errors are the real risk.)
  4. What does "unsatisfiable" mean and how would an agent react to it?
"""

import clingo


def solve(program, max_models=0):
    """
    Run clingo on an ASP program.

    Returns a dict:
      status:   "ok", "unsat" (no solution) or "error" (syntax/grounding problem)
      models:   list of answer sets, each a sorted list of atom strings
      messages: clingo's error/warning text, useful to feed back to an LLM
    """
    messages = []

    def logger(code, msg):
        messages.append(msg.strip())

    ctl = clingo.Control([str(max_models)], logger=logger)
    models = []

    try:
        ctl.add("base", [], program)
        ctl.ground([("base", [])])
        ctl.solve(on_model=lambda m: models.append(sorted(str(s) for s in m.symbols(shown=True))))
    except RuntimeError:
        return {"status": "error", "models": [], "messages": messages}

    return {"status": "ok" if models else "unsat", "models": models, "messages": messages}


def solve_cautious(program):
    """
    Run clingo in "cautious" mode: return only the atoms that are true in EVERY
    answer set.

    Why? A puzzle might allow several orderings, but if all of them agree on
    which option is true, the question is still answered. Cautious reasoning
    gives us exactly the conclusions that are guaranteed.

    Returns a dict with status ("ok", "unsat", "error"), atoms, and messages.
    """
    messages = []

    def logger(code, msg):
        messages.append(msg.strip())

    ctl = clingo.Control(["--enum-mode=cautious", "0"], logger=logger)
    last = []  # in cautious mode each new model is smaller; the last one is the answer

    try:
        ctl.add("base", [], program)
        ctl.ground([("base", [])])
        result = ctl.solve(on_model=lambda m: last.__setitem__(slice(None), [str(s) for s in m.symbols(shown=True)]))
    except RuntimeError:
        return {"status": "error", "atoms": [], "messages": messages}

    status = "ok" if result.satisfiable else "unsat"
    return {"status": status, "atoms": sorted(last), "messages": messages}


def atoms_to_answer(atoms):
    """Turn ["assign(asha,dog)", ...] into {"asha": "dog", ...}."""
    answer = {}
    for atom in atoms:
        sym = clingo.parse_term(atom)
        if sym.name == "assign" and len(sym.arguments) == 2:
            answer[str(sym.arguments[0])] = str(sym.arguments[1])
    return answer


if __name__ == "__main__":
    demo = """
    person(asha; ben; chen).
    pet(cat; dog; fish).
    1 { assign(P, X) : pet(X) } 1 :- person(P).   % each person has one pet
    1 { assign(P, X) : person(P) } 1 :- pet(X).   % each pet has one owner
    :- assign(asha, cat).
    assign(ben, fish).
    #show assign/2.
    """
    result = solve(demo)
    print("status:", result["status"])
    for m in result["models"]:
        print("answer set:", m, "->", atoms_to_answer(m))

    broken = "person(asha). :- assign(asha X)."
    print("\nbroken program ->", solve(broken))