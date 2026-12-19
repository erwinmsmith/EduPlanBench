"""Enrollment, full exercise inventories and anonymous assignment streams."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from ..bridge.source import HASHES, check, save
from ..pathway.source import (
    PROBLEMS,
    attach_answers,
    blocks,
    digest,
    fingerprint,
    normalized,
)
from ..portfolio.source import EXTRA, load, ranges
from ..transfer.integrated import integrate
from ..transfer.source import slices

USERS = "614c5f2753cc23f344bd51968f052564cfbe61694cd3eb7bccb0756a529f61c9"


def panels():
    previous = slices()
    audit = json.loads(Path(__file__).with_name("audit.json").read_text())
    earlier = [*ranges().values(), *[s["video"] for s in previous.values()]]
    for i, (a, b, h) in enumerate(audit["video"]):
        if (
            a != 3179221944 * (10 * i + 3) // 160
            or b - a + 1 != 4194304
            or any(l <= b and a <= r for part in earlier for l, r, _ in part)
        ):
            raise ValueError("Unexpected audit geometry")
    if len(audit["video"]) != 16:
        raise ValueError("Incomplete audit")
    return {**previous, "audit": audit}


def profiles(path, lookup):
    h = hashlib.sha256()
    result = defaultdict(dict)
    with path.open("rb") as f:
        for line in f:
            h.update(line)
            r = json.loads(line)
            if r["id"] not in lookup:
                continue
            k, i = lookup[r["id"]]
            if i in result[k]:
                raise ValueError("Duplicate profile")
            result[k][i] = (r["course_order"], r["enroll_time"])
    if h.hexdigest() != USERS:
        raise ValueError("Wrong student source")
    return result


def sample_logs(root, frame, *, manifest=None):
    lookup = {}
    samples = {}
    for k, spec in (panels() if manifest is None else manifest).items():
        rows = {}
        for raw in blocks(root / "relations/user-video.json", spec["video"]):
            for line in raw.splitlines()[1:-1]:
                row = json.loads(line)
                if not any(r["video_id"] in frame for r in row["seq"]):
                    continue
                user = row["user_id"]
                if user in lookup:
                    raise ValueError("Student overlap")
                lookup[user] = (k, len(rows))
                rows[user] = (None, [])
        receipt = attach_answers(root / "relations/user-problem.json", rows)
        if digest(receipt) != spec["answer_receipt"]:
            raise ValueError("Submission page mismatch")
        samples[k] = [sorted(log) for _, log in rows.values()]
    return samples, profiles(root / "entities/user.json", lookup)


def registrations(profile):
    if not profile:
        return {}
    courses, dates = profile
    if len(courses) != len(dates):
        return {}
    by_course = defaultdict(list)
    for cid, date in zip(courses, dates, strict=True):
        by_course["C_" + str(cid).removeprefix("C_")].append(date)
    return {
        c: datetime.fromisoformat(ds[0])
        for c, ds in by_course.items()
        if len(ds) == 1 and ds[0]
    }


def resources(courses):
    owners = defaultdict(set)
    for course in courses:
        for i, r in enumerate(course["resource"]):
            ex = r["resource_id"]
            if ex.startswith("Ex_"):
                owners[ex].add((course["id"], i))
    return dict(owners)


def exercise_index(path, owners, wanted):
    """No question-to-course inference from the numeric proximity of IDs."""
    mapping = defaultdict(set)
    with path.open("rb") as f:
        for line in f:
            e, q = line.split()
            i = int(q[3:])
            if i in wanted:
                mapping[i].add(e.decode())
    selected = set(owners) | {e for es in mapping.values() for e in es}
    inventory = defaultdict(set)
    with path.open("rb") as f:
        for line in f:
            e, q = line.split()
            e = e.decode()
            if e in selected:
                inventory[e].add(int(q[3:]))
    return {i: next(iter(es)) for i, es in mapping.items() if len(es) == 1}, inventory


def raw(path):
    with path.open("rb") as f:
        for r in map(json.loads, f):
            yield (
                int(str(r["problem_id"]).removeprefix("Pm_")),
                r["exercise_id"],
                r.get("location"),
                r.get("title"),
                r.get("content"),
                r.get("option"),
                r.get("answer"),
                r.get("context_id") or [],
            )


def forms(items, inventory, contexts):
    result = defaultdict(dict)
    for i, e, loc, title, stem, opts, ans, ctx in items:
        if e in inventory:
            if i in result[e]:
                raise ValueError("Repeated metadata key")
            h = fingerprint(stem, opts, ans) if ans is not None else None
            contexts[e, i] = (ctx, digest(normalized(stem or "")))
            result[e][i] = (normalized(title or ""), normalized(loc or ""), h)
    return result


def signature(rows, members):
    """Preserve multiplicity. No partial assignment or missing answer keys."""
    if not rows or rows.keys() != members or not all(all(row) for row in rows.values()):
        return None
    return digest(sorted(rows.values()))


class Resolver:
    def __init__(self, owners, inventory, items):
        self.members = inventory
        self.owners = owners
        self.items = items
        self.signatures = {
            e: signature(items.get(e, {}), members) for e, members in inventory.items()
        }
        self.by_form = defaultdict(set)
        for e in owners:
            if self.signatures.get(e):
                self.by_form[self.signatures[e]].add(e)

    def resolve(self, source, registered, opened):
        direct = source in self.owners
        possible = (
            (source,) if direct else self.by_form.get(self.signatures.get(source), ())
        )
        if not possible:
            return "incomplete_or_unknown", None
        matches = [
            (course, slot, e)
            for e in possible
            for course, slot in self.owners[e]
            if course in registered and registered[course] <= opened
        ]
        if len(matches) != 1:
            return "ambiguous" if matches else "not_enrolled_at_open", None
        return "direct" if direct else "equivalent", matches[0]


def index_catalog(data, items, owners):
    library, lookup = integrate(data)
    graphs = {}
    handle = {}
    slots = defaultdict(lambda: defaultdict(set))
    for key, (g, ids) in lookup.items():
        c = data["graphs"][key]["course"]
        if graphs.setdefault(c, g) != g:
            raise ValueError("Multiple disciplines require separate projections")
        for h, i in ids.items():
            handle[c, h] = i
    for e, parents in owners.items():
        for c, slot in parents:
            for _, _, h in items.get(e, {}).values():
                if (c, h) in handle:
                    slots[graphs[c]][handle[c, h]].add(slot)
    unique = {
        k: {i: next(iter(ss)) for i, ss in m.items() if len(ss) == 1}
        for k, m in slots.items()
    }
    return library, graphs, handle, unique


def waves(occasions):
    """Only disjoint assignment intervals may serve as each other's history."""
    groups = []
    for s in sorted(occasions, key=lambda s: (s["start"], s["slot"])):
        if not groups or s["start"] > groups[-1]["end"]:
            groups.append({"start": s["start"], "end": s["end"], "work": []})
        groups[-1]["work"].append(s)
        groups[-1]["end"] = max(groups[-1]["end"], s["end"])
    return groups


def sections(courses, inventory, contexts, graphs):
    """Separate direct-ID diagnostic. Require both a specific section and a shared video leaf."""
    names = {}
    by_question = {}
    for course in courses:
        c = course["id"]
        videos = defaultdict(dict)
        for i, r in enumerate(course["resource"]):
            part = tuple(r["titles"][:2])
            if len(part) == 2 and all(part) and r["resource_id"].startswith("V_"):
                videos[part][int(r["resource_id"][2:])] = i
        cases = []
        families = {}
        for r in course["resource"]:
            e = r["resource_id"]
            if e not in inventory:
                continue
            part = tuple(r["titles"][:2])
            for q in sorted(inventory[e]):
                if (e, q) not in contexts:
                    continue
                ctx, stem = contexts[e, q]
                matching = sorted({videos[part][v] for v in ctx if v in videos[part]})
                if matching:
                    by_question[c, e, q] = len(cases)
                    cases.append(
                        [part, matching, families.setdefault(stem, len(families))]
                    )
        if cases:
            names[graphs.get(c, digest(c))] = {"name": course["name"], "cases": cases}
    return names, by_question


def project(
    logs, roster, mapping, resolver, index, section_index, *, direct_only=False
):
    _library, graphs, handle, slots = index
    counts = Counter(sampled=len(logs))
    streams = []
    for row, log in enumerate(logs):
        registered = registrations(roster.get(row))
        counts.update(
            with_answers=int(bool(log)),
            registered=int(bool(registered)),
            submissions=len(log),
        )
        grouped = defaultdict(list)
        for stamp, q, y in log:
            i = int(q[3:])
            if i not in mapping:
                counts["no_unique_exercise"] += 1
                continue
            grouped[mapping[i]].append((datetime.fromisoformat(stamp), i, y))
        work = defaultdict(list)
        used = set()
        for e, attempts in sorted(grouped.items(), key=lambda x: (min(x[1])[0], x[0])):
            start = min(attempts)[0]
            status, match = resolver.resolve(e, registered, start)
            if not match:
                counts[status] += len(attempts)
                continue
            if direct_only and status != "direct":
                counts["excluded_equivalent"] += len(attempts)
                continue
            c, slot, _canonical = match
            if (c, slot) in used:
                counts["repeated_slot"] += len(attempts)
                continue
            used.add((c, slot))
            counts[status] += len(attempts)
            key = graphs.get(c)
            evidence = []
            # Audit-only view. Include marks on unlabelled questions, using
            # an exercise-local position, with identical rows exchangeable.
            rows = resolver.items.get(e, {})
            if resolver.signatures.get(e):
                rank = {x: i for i, x in enumerate(sorted(set(rows.values())))}
                ordinal = {i: rank[v] for i, v in rows.items()}
            else:
                ordinal = {i: n for n, i in enumerate(sorted(resolver.members[e]))}
            section = []
            for stamp, i, y in sorted(attempts):
                if status == "direct" and (c, e, i) in section_index:
                    section.append([section_index[c, e, i], y])
                h = resolver.items.get(e, {}).get(i, (None, None, None))[-1]
                j = handle.get((c, h))
                if j is not None and slots.get(key, {}).get(j) == slot:
                    evidence.append([j, y])
            day = registered[c].date()

            def offset(ts, day=day):
                return (ts - datetime.combine(day, datetime.min.time())).total_seconds()

            work[c].append(
                {
                    "start": offset(start),
                    "end": offset(max(attempts)[0]),
                    "slot": slot,
                    "direct": status == "direct",
                    "paper": sorted((ordinal[i], y) for t, i, y in attempts),
                    "marks": evidence,
                    "section": section,
                    "total": len(attempts),
                }
            )
        for c, assignments in sorted(work.items()):
            key = graphs.get(c, digest(c))
            streams.append({"row": row, "graph": key, "work": assignments})
    if counts["submissions"] != sum(
        counts[x]
        for x in (
            "excluded_equivalent",
            "no_unique_exercise",
            "incomplete_or_unknown",
            "ambiguous",
            "not_enrolled_at_open",
            "repeated_slot",
            "direct",
            "equivalent",
        )
    ):
        raise ValueError("Lost attempts")
    return {"stats": dict(counts), "streams": streams}


def build(root, folder, data, samples, rosters, items):
    with (root / "entities/course.json").open() as f:
        courses = list(map(json.loads, f))
        owners = resources(courses)
    wanted = {
        int(q[3:]) for part in samples.values() for log in part for ts, q, y in log
    }
    mapping, inventory = exercise_index(
        root / "relations/exercise-problem.txt", owners, wanted
    )
    contexts = {}
    metadata = forms(items, inventory, contexts)
    resolver = Resolver(owners, inventory, metadata)
    index = index_catalog(data, metadata, owners)
    names, section_index = sections(courses, inventory, contexts, index[1])
    save(folder, "sections", names)
    save(folder, "slots", {k: sorted(m.items()) for k, m in index[-1].items()})
    for k, logs in samples.items():
        part = project(logs, rosters[k], mapping, resolver, index, section_index)
        strict = project(
            logs, rosters[k], mapping, resolver, index, section_index, direct_only=True
        )
        part["direct_streams"] = strict["streams"]
        save(folder, k, part)


def generate(root, catalog, folder, *, manifest=None):
    from ..bridge.source import bank
    from ..pathway.source import catalog as original_index

    if folder.resolve() == catalog.resolve():
        raise ValueError("Keep the upstream inputs separate")
    check(root / "entities/course.json", HASHES["entities/course.json"])
    check(
        root / "relations/exercise-problem.txt", EXTRA["relations/exercise-problem.txt"]
    )
    check(root / "entities/problem.json", PROBLEMS)
    samples, rosters = sample_logs(
        root, original_index(root, bank())[0], manifest=manifest
    )
    build(
        root,
        folder,
        load(catalog, "catalog"),
        samples,
        rosters,
        raw(root / "entities/problem.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("catalog", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    generate(args.root, args.catalog, args.folder)
