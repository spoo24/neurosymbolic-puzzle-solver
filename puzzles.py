"""
puzzles.py

The test set. Each puzzle has a natural-language description and its single
correct answer. Every answer is written as assign(Entity, Value) so both the
LLM-only baseline and the LLM + clingo pipeline can be scored the same way.

Why renamed people in the classic puzzles?
  Famous puzzles (like the multiple-dwelling puzzle) appear in training data,
  so an LLM may recall the answer instead of reasoning. Renaming reduces that
  memorisation effect. This is called data contamination, and it is a real
  concern in LLM evaluation (good interview and PhD discussion point).
"""

PUZZLES = [
    {
        "id": "pets",
        "difficulty": "easy",
        "text": (
            "Asha, Ben and Chen each own exactly one pet: a cat, a dog or a fish. "
            "No two people own the same pet. Asha does not own the cat. "
            "Ben owns the fish. Who owns which pet?"
        ),
        "answer": {"asha": "dog", "ben": "fish", "chen": "cat"},
    },
    {
        "id": "floors",
        "difficulty": "medium",
        "text": (
            "Kavya, Ravi, Meera, Arjun and Sneha live on different floors of a "
            "five-floor building (floors 1 to 5, 1 is the bottom). "
            "Kavya does not live on the top floor. Ravi does not live on the bottom floor. "
            "Meera lives on neither the top nor the bottom floor. "
            "Arjun lives on a higher floor than Ravi. "
            "Sneha does not live on a floor adjacent to Meera's. "
            "Meera does not live on a floor adjacent to Ravi's. "
            "Which floor does each person live on?"
        ),
        "answer": {"sneha": "1", "ravi": "2", "kavya": "3", "meera": "4", "arjun": "5"},
    },
]

# Hand-written ASP for each puzzle. Used only to check that every puzzle has
# exactly one solution and that the stored answer is correct.
REFERENCE_ASP = {
    "pets": """
        person(asha; ben; chen).
        pet(cat; dog; fish).
        1 { assign(P, X) : pet(X) } 1 :- person(P).
        1 { assign(P, X) : person(P) } 1 :- pet(X).
        :- assign(asha, cat).
        assign(ben, fish).
        #show assign/2.
    """,
    "floors": """
        person(kavya; ravi; meera; arjun; sneha).
        floor(1..5).
        1 { assign(P, F) : floor(F) } 1 :- person(P).
        1 { assign(P, F) : person(P) } 1 :- floor(F).
        :- assign(kavya, 5).
        :- assign(ravi, 1).
        :- assign(meera, 1).
        :- assign(meera, 5).
        :- assign(arjun, A), assign(ravi, R), A <= R.
        :- assign(sneha, S), assign(meera, M), |S - M| = 1.
        :- assign(meera, M), assign(ravi, R), |M - R| = 1.
        #show assign/2.
    """,
}


if __name__ == "__main__":
    from solver import solve, atoms_to_answer

    for p in PUZZLES:
        result = solve(REFERENCE_ASP[p["id"]])
        answers = [atoms_to_answer(m) for m in result["models"]]
        unique = len(answers) == 1
        correct = unique and answers[0] == p["answer"]
        print(f"{p['id']:<8} solutions={len(answers)}  unique={unique}  matches_stored_answer={correct}")