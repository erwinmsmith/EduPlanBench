"""Independent controls for selecting a comparison case and an instructional role."""

from collections import Counter, defaultdict
from fractions import Fraction

from .core import Batch


def catalog_reviews(size, make_choices):
    # Compile the two possible uses of every linked question before reading
    # any student's work. The filter can drop any unsupported citation.
    catalog = set()
    for y in (0, 1):
        catalog.update(make_choices((Batch((), tuple((i, y) for i in range(size))),)))
    return tuple(sorted(catalog))


def scan(catalog, history):
    marks = {i: y for b in history for i, y in b.marks}
    for r in catalog:
        if marks.get(r.example) == int(r.method == "worked_contrast"):
            return r
    return None


def development_counts(part, panel):
    counts = defaultdict(Counter)
    for stream in part["streams" if panel == "extended" else "direct_streams"]:
        for work in stream["work"]:
            for q, y in work["section" if panel == "section" else "marks"]:
                counts[stream["graph"], q][y] += 1
                counts[None, None][y] += 1
    return dict(counts)


def case_only(catalog, seen, counts, graph):
    """Keep submitted identities, mask old grades, use development frequencies."""

    def likelihood(r):
        c = counts.get((graph, r.example), counts.get((None, None), Counter()))
        return (
            Fraction(c[int(r.method == "worked_contrast")], sum(c.values()))
            if c
            else Fraction()
        )

    return max((r for r in catalog if r.example in seen), key=likelihood, default=None)


def replan(book, slots, current):
    """Plan all live repairs against the catalog, without sampling future grades.

    Keep the largest set of distinct possible paired checks, then the largest
    overall check pool. Prefer already grounded lessons when otherwise tied.
    """
    from dataclasses import replace
    from functools import lru_cache

    from .core import Term

    # This object deliberately has no learner records or future assignment list.
    public = Term(book, slots, ())

    @lru_cache(None)
    def solve(state):
        if not state.errors:
            used = {book.family[q] for q in state.shown} | {
                book.family[q] for b in state.history for q, y in b.marks
            }
            closed = {s for block in state.history for s in block.slots}
            pool = set()
            contrasts = set()
            for cases, pair in state.pending:
                for i in cases:
                    if slots[i] in closed or book.family[i] in used:
                        continue
                    pool.add(book.family[i])
                    if pair:
                        contrasts.add(book.family[i])
            return (len(contrasts), len(pool), 0), ()
        menu = public.menu(state)
        if not menu:
            return solve(replace(state, errors=state.errors[1:]))

        def evaluate(action):
            (pairs, all_cases, old), tail = solve(public.commit(state, action, menu))
            grounded = int(book.role(state.context(), action) == "successful")
            return (pairs, all_cases, old + grounded), (action, *tail)

        return max((evaluate(a) for a in sorted(menu)), key=lambda v: v[0])

    _, plan = solve(current)
    return plan[0]
