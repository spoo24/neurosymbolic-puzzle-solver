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