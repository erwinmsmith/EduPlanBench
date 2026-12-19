"""Audit precommitted checks and the follow-up lesson they actually support."""

from dataclasses import asdict, dataclass

from .core import Snapshot


@dataclass(frozen=True)
class Followup:
    source: int
    check: int
    lecture: str
    operation: str
    comparison: tuple
    corrections: tuple


def respond(book, source, action, case, grade):
    """A correct independent check supplies a worked example for the old error.

    With a second error, correct both cases together. This yields an executable
    review outline. No claim that the student has mastered the underlying skill.
    """
    if case not in book.tests[source][action.route] or grade not in (0, 1):
        raise ValueError("Unrelated or ungraded follow-up")
    return Followup(
        source,
        case,
        book.media[source][action.route.topic][0],
        action.route.skill,
        (case,) if grade else (),
        (source,) if grade else (source, case),
    )


def paper_views(releases):
    return tuple(
        tuple(
            sorted((a["slot"], tuple(tuple(x) for x in a["paper"])) for a in r["work"])
        )
        for r in releases
    )


def first_checks(term, n, tests):
    old = {term.book.family[i] for b in term.blocks[: n + 1] for i, _ in b.marks}
    for k in range(n + 1, len(term.blocks)):
        block = term.blocks[k]
        found = tuple(
            (j, y)
            for j, y in block.marks
            if j in tests and term.book.family[j] not in old
        )
        if found:
            return k, found
        old.update(term.book.family[j] for j, y in block.marks)
    return None, ()


def inspect(term, key, papers, totals, groups, raw_groups, traces):
    """Fresh reset per error. The course-level audit separately retains disclosures."""
    b = term.book
    for n, current in enumerate(term.blocks):
        for i, grade in current.marks:
            if grade or not b.skills[i]:
                continue
            history = term.blocks[: n + 1]
            state = Snapshot(history, errors=(i,))
            menu = term.menu(state)
            options = set()
            answered = set()
            for a, tests in menu.items():
                k, marks = first_checks(term, n, tests)
                options.add(tuple(j for j, y in marks))
                if marks:
                    answered.add(a)
                # Compare direct requests only. Multiple alternatives for
                # the same withheld example must not multiply witnesses.
                if a.example != -1:
                    continue
                for j, y in marks:
                    follow = respond(b, i, a, j, y)
                    groups[key, history, i, a, j].add(y)
                    raw_groups[key, papers[: n + 1], i, a, j].add(y)
                    traces.append(
                        {
                            "course": b.name,
                            "release": n + 1,
                            "check_release": k + 1,
                            "action": asdict(a),
                            "grade": y,
                            "review": asdict(follow),
                        }
                    )
            totals.update(
                eligible=int(bool(menu)),
                multiple=int(len(menu) > 1),
                observed=int(bool(answered)),
                distinct_checks=int(len(options - {()}) > 1),
                no_check_on_branch=int(bool(answered) and () in options),
                paired_observed=int(any(a.example != -1 for a in answered)),
            )


def contradictions(groups):
    return sum(len(flags) > 1 for flags in groups.values())
