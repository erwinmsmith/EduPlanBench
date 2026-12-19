"""A real recipient and an anonymous, separately marked reference paper."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace

from .core import Result, Teacher, lesson, play, valid
from .orders import best_fixed, delete_bound, optimum, run


@dataclass(frozen=True)
class Revision:
    earlier: int
    reference_case: int
    reference_grade: int
    own_grade: int
    activity: str
    video: str | None


@dataclass(frozen=True)
class Conference:
    comparison: Result
    own_links: tuple
    revisions: tuple


def teach(book, recipient, reference, teacher):
    """Use another cohort's cases for preparation. Keep the two grade sources separate."""
    if recipient.bank != reference.bank:
        raise ValueError("Incompatible reference")
    # Only this stage deals with a peer's grades. The recipient's past stays intact.
    preparation = replace(recipient, answers=reference.answers, current=None)
    evidence = play(book, preparation, teacher)
    own = tuple(zip(recipient.menu.cases, recipient.answers, strict=True))
    closing = lesson(book, recipient.menu, teacher.notes, own)
    if not evidence.passed or not valid(book, recipient, own, closing):
        raise RuntimeError("Unsupported lesson")
    # Keep the very cases selected during preparation. Once the student's own
    # marks arrive, the activity can change, not the already inspected evidence.
    own_grades = dict(own)
    reference_grades = dict(evidence.opened)
    revisions = []
    for link in evidence.links:
        j = link.returned
        theirs = reference_grades[j]
        mine = own_grades[j]
        activity = {
            (0, 0): "guided_correction",
            (1, 0): "compare_then_correct",
            (0, 1): "explain_to_peer",
            (1, 1): "compare_successes",
        }[theirs, mine]
        video = None if mine else book.media[j][recipient.menu.topic][0]
        revisions.append(Revision(link.earlier, j, theirs, mine, activity, video))
    return Conference(evidence, closing, tuple(revisions))


def group_key(e, view):
    if view == "menu":
        return e.bank, e.need
    if view == "topic":
        return e.menu, e.old
    if view == "course":
        return e.menu, e.history, e.current.shape
    raise ValueError(view)


def bounds(rows, view):
    """Search costs when policies may condition on the stated prior information."""
    by = defaultdict(list)
    totals = Counter(episodes=0, fixed=0, skip=0, adaptive=0, strict_groups=0)
    for e in rows:
        if e.branching:
            by[group_key(e, view)].append(e)
    for vs in by.values():
        f, z, d, *_ = certificate([r.answers for r in vs], vs[0].need)
        totals.update(
            episodes=len(vs), fixed=f, skip=z, adaptive=d, strict_groups=int(z > d)
        )
    return totals


def certificate(rows, need):
    n = len(rows[0])
    f, d, order, branches = optimum(rows, need, n)
    z = delete_bound(rows, need, f, d)
    if not d <= z <= f:
        raise RuntimeError("Invalid deletion bound")
    if (
        sum(len(run(y, need, order, branches)) for y in rows) != d
        or sum(len(run(y, need, order)) for y in rows) != f
    ):
        raise RuntimeError("Order failed to replay")
    return f, z, d, order, branches


def signature(e):
    return tuple(h for i, h, n in e.old)


def memory(rows, k, peek=False):
    """All past item positions and the most recent k completed batches are public."""
    grouped = defaultdict(Counter)
    for e in rows:
        key = (
            e.menu,
            tuple(b.shape for b in e.history),
            e.history[-k:] if k else (),
            e.current if peek else e.current.shape,
        )
        grouped[key][signature(e)] += 1
    return sum(max(c.values()) for c in grouped.values())


def collisions(rows, peek):
    groups = defaultdict(list)
    for e in rows:
        obs = e.current if peek else e.current.shape
        groups[e.menu, tuple(b.shape for b in e.history), e.history[-1], obs].append(e)
    for group in groups.values():
        for n, a in enumerate(group):
            for b in group[n + 1 :]:
                if signature(a) == signature(b):
                    continue
                k = 0
                for x, y in zip(reversed(a.history), reversed(b.history), strict=True):
                    if x != y:
                        break
                    k += 1
                yield k, a, b


def summary(rows):
    curve = []
    for k in range(max((len(r.history) for r in rows), default=0) + 1):
        curve.append(memory(rows, k))
        if curve[-1] == len(rows):
            break
    return {
        "cases": len(rows),
        "no_history": curve[0],
        "previous": curve[min(len(curve) - 1, 1)],
        "previous_and_current": memory(rows, 1, True),
        "depth": len(curve) - 1,
    }, curve


def describe(book, group, proof, records, peek):
    k, a, b = group
    f, z, d, order, tree = proof
    # Store only an anonymous pattern histogram and the relevant grades for inspection.
    return {
        "course": book.name,
        "topic": a.menu.topic,
        "earlier": [i + 1 for i in a.menu.earlier],
        "cases": [i + 1 for i in a.menu.cases],
        "lags": [lag for i, y, lag in a.old],
        "shared": k,
        "gap_seconds": [
            [e.gaps[lag - 1] for i, h, lag in e.old] if e.gaps else [] for e in (a, b)
        ],
        "peek": peek,
        "histories": [signature(a), signature(b)],
        "recipient_marks": [a.answers, b.answers],
        "patterns": [
            {"grades": y, "n": n}
            for y, n in sorted(Counter(r.answers for r in records).items())
        ],
        "fixed": f,
        "skip": z,
        "adaptive": d,
        "order": order,
        "tree": tree,
    }


def crossed(library, targets, references, policies):
    """All matching records, including one-sided histories and non-branching menus."""
    catalog = defaultdict(list)
    for r in references:
        catalog[r.bank].append(r)
    proofs = {}
    totals = Counter(
        targets=len(targets),
        eligible=0,
        branching=0,
        delayed=0,
        strict=0,
        strict_delayed=0,
        assignments=0,
        fixed=0,
        skip=0,
        adaptive=0,
    )
    selected = []
    delayed = []
    totals.update(changed_material=0, changed_corrections=0)
    for e in targets:
        match = catalog[e.bank]
        if not match:
            continue
        key = e.bank, e.need
        if key not in proofs:
            proofs[key] = certificate([r.answers for r in match], e.need)
        f, z, d, _order, _tree = proofs[key]
        totals.update(
            eligible=1,
            branching=int(e.branching),
            delayed=int(e.branching and e.delayed),
            strict=int(z > d),
            assignments=len(match),
            fixed=f,
            skip=z,
            adaptive=d,
        )
        if e.delayed and len(e.answers) >= 3:
            delayed.append(e)
        if z > d and e.delayed:
            selected.append(e)
            totals.update(strict_delayed=1)
        book = library[e.menu.course]
        # Replay each distinct reference pattern. Identical vectors yield identical traces.
        count = Counter(r.answers for r in match)
        measured = 0
        for y, r in {r.answers: r for r in match}.items():
            session = teach(book, e, r, Teacher(book, policies.choose("adaptive")))
            measured += count[y] * len(session.comparison.opened)
            if f > d:
                frozen = teach(book, e, r, Teacher(book, policies.choose("fixed")))

                def actions(task, errors):
                    return {
                        (a.earlier, a.reference_case)
                        for a in task.revisions
                        if not errors or not a.own_grade
                    }

                totals.update(
                    changed_material=count[y]
                    * int(actions(frozen, False) != actions(session, False)),
                    changed_corrections=count[y]
                    * int(actions(frozen, True) != actions(session, True)),
                )
        if measured != d:
            raise RuntimeError("Wrong archive policy")
    examples = []
    for peek in (False, True):
        matched = list(collisions(selected, peek))
        key = "peek" if peek else "sealed"
        totals[key + "_pairs"] = len(matched)
        totals[key + "_cases"] = len({id(e) for k, a, b in matched for e in (a, b)})
        totals[key + "_depth"] = max((k + 1 for k, a, b in matched), default=0)
        for group in matched:
            _, e, _ = group
            examples.append(
                describe(
                    library[e.menu.course],
                    group,
                    proofs[e.bank, e.need],
                    catalog[e.bank],
                    peek,
                )
            )
    # A stronger test: the initial action itself must use the old grades.
    # For one history even conditional deletion cannot attain the adaptive cost.
    totals.update(root_pairs=0, root_depth=0, root_peek=0)
    for k, a, b in collisions(delayed, False):
        if a.need == b.need:
            continue
        if b.branching:
            a, b = b, a
        if not a.branching:
            continue
        proof = proofs[a.bank, a.need]
        if proof[1] <= proof[2]:
            continue
        records = catalog[a.bank]
        costs = [first_costs([r.answers for r in records], e.need) for e in (a, b)]
        best = [{i for i, v in enumerate(c) if v == min(c)} for c in costs]
        if best[0].isdisjoint(best[1]):
            item = describe(library[a.menu.course], (k, a, b), proof, records, False)
            item["first_costs"] = costs
            examples.append(item)
            totals.update(root_pairs=1, root_peek=int(a.current == b.current))
            totals["root_depth"] = max(totals["root_depth"], k + 1)
    return totals, examples


def first_costs(rows, need):
    """Exact optimum after committing to each possible first probe."""
    n = len(rows[0])
    costs = []
    for i in range(n):
        left = tuple(j for j in range(n) if j != i)
        costs.append(
            len(rows)
            + sum(
                best_fixed([r for r in rows if r[i] == y], need - {y}, left)[0]
                for y in (0, 1)
            )
        )
    return tuple(costs)
