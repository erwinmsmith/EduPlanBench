"""Teaching requests drawn from previously submitted work, without a grade filter."""

import json
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from ..conference.core import Episode, Menu
from ..longitudinal.core import Return
from ..offering.feedback import paper_views
from ..offering.source import waves

TOPIC = "时间"
PANELS = (
    "rolling",
    "rolling_pair",
    "cumulative",
    "chapter_pair",
    "operation",
    "operation_triples",
    "portfolio",
    "transfer",
    "transfer_triples",
)


def rubric(lookup):
    data = json.loads(Path(__file__).with_name("rubric.json").read_text())
    results = {}
    for g, rows in data.items():
        keys = {h: i for k, ids in lookup.values() if k == g for h, i in ids.items()}
        mapped = {keys[r["item"]]: r for r in rows}
        if len(mapped) != len(rows):
            raise ValueError("Duplicate rubric entry")
        results[g] = mapped
    return results


def recover(book, positions, batches):
    """Use an exact assignment slot. Never choose between contradictory copies."""
    history = []
    used = set()
    for batch, paper in zip(batches, paper_views(batches), strict=True):
        observations = defaultdict(set)
        for assignment in batch["work"]:
            table = positions.get(assignment["slot"], {})
            for j, y in assignment["paper"]:
                if j in table:
                    observations[table[j]].add(y)
            # Previously certified observations also cover partially indexed forms.
            for i, y in assignment["marks"]:
                observations[i].add(y)
        families = defaultdict(list)
        for i, ys in observations.items():
            if not ys.issubset({0, 1}):
                raise ValueError("Nonbinary result")
            families[book.family[i]].append(i)
        marks = []
        for family, items in families.items():
            if (
                family not in used
                and len(items) == 1
                and len(observations[items[0]]) == 1
            ):
                i = items[0]
                marks.append((i, next(iter(observations[i]))))
        used.update(families)
        history.append(Return(paper, tuple(sorted(marks))))
    return tuple(history)


@dataclass(frozen=True)
class Record:
    course: str
    owner: tuple
    stream: tuple
    intervals: tuple
    events: tuple
    lessons: tuple = ()

    def marks(self):
        return {i: y for b in self.stream for i, y in b.marks}


def record(k, t, book, positions, events, lessons=()):
    groups = waves(t["work"])
    return Record(
        t["graph"],
        (k, t["row"]),
        recover(book, positions, groups),
        tuple((b["start"], b["end"]) for b in groups),
        tuple(events),
        tuple(lessons),
    )


def split(rows, labels, narrow):
    by = defaultdict(list)
    for i, y in rows:
        if i in labels:
            name = labels[i]["operation"] if narrow else "runtime"
            if name:
                by[name].append((i, y))
    return by


def requests(book, labels, rec):
    """Independent checkpoints. A portfolio is opened only after the last submission."""
    seq = rec.stream
    yield from chapters(book, labels, rec)
    yield from rolling(book, labels, rec)
    for narrow in (True, False):
        base = "operation" if narrow else "transfer"
        groups = [split(b.marks, labels, narrow) for b in seq]
        for end, group in enumerate(groups):
            if not group:
                continue
            gaps = tuple(
                rec.intervals[end][0] - v[1] for v in reversed(rec.intervals[:end])
            )
            for name, current in group.items():
                variants = [(base, current, seq[end])]
                variants.extend(
                    (base + "_triples", v, seq[end]) for v in combinations(current, 3)
                )
                if narrow:
                    rest = sorted(
                        row for future in groups[end:] for row in future.get(name, ())
                    )
                    closed = Return(
                        tuple(p for b in seq[end:] for p in b.paper),
                        tuple(x for b in seq[end:] for x in b.marks),
                    )
                    variants.append(("portfolio", rest, closed))
                for panel, marks, work in variants:
                    ids = tuple(j for j, _ in marks)
                    earliest = min(book.rank[j] for j in ids)
                    grades = tuple(y for _, y in marks)
                    for u, past in enumerate(groups[:end]):
                        old = tuple(
                            (i, h, end - u)
                            for i, h in past.get(name, ())
                            if book.rank[i] <= earliest
                        )
                        if old:
                            m = Menu(
                                rec.course, TOPIC, ids, tuple(i for i, h, lag in old)
                            )
                            yield panel, Episode(m, seq[:end], work, old, grades, gaps)


def references(targets, records):
    """One actual answer vector per matching prior learner, regardless of extra items."""
    wanted = defaultdict(set)
    owners = set()
    for e in targets:
        wanted[e.menu.course].add(e.bank)
    for rec in records:
        identity = rec.owner, rec.course
        if identity in owners:
            raise ValueError("Repeated reference course")
        owners.add(identity)
        marks = rec.marks()
        for course, topic, cases in sorted(wanted[rec.course]):
            if all(j in marks for j in cases):
                m = Menu(course, topic, cases, ())
                yield Episode(m, (), None, (), tuple(marks[j] for j in cases))


def chapters(book, labels, rec):
    """One review per receiving chapter, with actual chronological separation."""
    seq = rec.stream
    graded = defaultdict(list)
    for n, b in enumerate(seq):
        for i, y in b.marks:
            if i in labels:
                graded[book.rank[i]].append((n, i, y))
    for rank, rows in sorted(graded.items()):
        start = rows[0][0]
        end = rows[-1][0]
        past = defaultdict(list)
        for n, b in enumerate(seq[:start]):
            for i, y in b.marks:
                if i in labels and book.rank[i] < rank:
                    past[book.rank[i]].append((i, y, start - n))
        if not past:
            continue
        selected = sorted((i, y) for n, i, y in rows)
        ids = tuple(i for i, y in selected)
        truth = tuple(y for i, y in selected)
        current = Return(
            tuple(s for b in seq[start : end + 1] for s in b.paper),
            tuple(x for b in seq[start : end + 1] for x in b.marks),
        )
        gaps = tuple(
            rec.intervals[start][0] - v[1] for v in reversed(rec.intervals[:start])
        )
        for kind, old in [
            ("cumulative", tuple(x for items in past.values() for x in items)),
            *(("chapter_pair", tuple(items)) for items in past.values()),
        ]:
            menu = Menu(rec.course, TOPIC, ids, tuple(i for i, y, lag in old))
            yield kind, Episode(menu, seq[:start], current, old, truth, gaps)


def rolling(book, labels, rec):
    """A new lesson at each actual return. Every completed batch becomes history."""
    for end, b in enumerate(rec.stream):
        rows = [(j, y) for j, y in b.marks if j in labels]
        if not rows:
            continue
        ids = tuple(i for i, y in rows)
        earliest = min(book.rank[j] for j in ids)
        past = defaultdict(list)
        for n, previous in enumerate(rec.stream[:end]):
            for i, h in previous.marks:
                if i in labels and book.rank[i] <= earliest:
                    past[book.rank[i]].append((i, h, end - n))
        if not past:
            continue
        gaps = tuple(
            rec.intervals[end][0] - v[1] for v in reversed(rec.intervals[:end])
        )
        for kind, old in [
            ("rolling", tuple(x for items in past.values() for x in items)),
            *(("rolling_pair", tuple(items)) for items in past.values()),
        ]:
            menu = Menu(rec.course, TOPIC, ids, tuple(i for i, h, lag in old))
            yield (
                kind,
                Episode(
                    menu, rec.stream[:end], b, old, tuple(y for i, y in rows), gaps
                ),
            )
