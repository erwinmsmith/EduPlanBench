"""Support for time-ordered goals and for alternative native labels, without imputing outcomes."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

from .signals import Plain, boundary, sha


def coverage(cache, raw, production, out):
    bank = json.loads((production / "art/T3.json").read_text())
    items = json.loads((production / "art/items.json").read_text())["items"]
    roster = {t["key"]: t for t in bank}
    lookup = {tuple(v): i for i, v in enumerate(items)}
    with cache.open("rb") as f:
        db = Plain(f).load()
    tags = defaultdict(set)
    multi = set()
    with gzip.open(raw) as f:
        for line in f:
            r = json.loads(line)
            for q, k in zip(r["questions"], r["concepts"], strict=True):
                if q.isdigit() and k.isdigit():
                    tags[int(q)].add(int(k))
            for q, info in r["question_texts"].items():
                if q.isdigit() and len(info.get("kc_routes", ())) > 1:
                    multi.add(int(q))
    counts = Counter()
    for uid, seq in db.items():
        key = sha("kt4-student|" + uid)
        if key not in roster:
            continue
        counts["students"] += 1
        t = roster[key]
        pool = {s["k"] for s in t["kcs"]}
        practice = {items[i][1] for kc in t["kcs"] for i in kc["pool"]}
        probes = {items[i][1] for kc in t["kcs"] for i in kc["probe"]}
        assert practice.isdisjoint(probes)
        cut = boundary(seq, 150)
        future = seq[cut:]
        ids = {q for _, q, _, _ in future}
        relevant = [r for r in future if r[2] in pool and (r[2], r[1]) in lookup]
        blocks = [list(rows) for time, rows in groupby(relevant, key=lambda r: r[0])]
        visits = Counter(k for b in blocks for k in {r[2] for r in b})
        counts.update(
            {
                "postcut_observations": len(relevant),
                "with_observations": int(bool(relevant)),
                "with_two_timestamps": int(len(blocks) > 1),
                "same_skill_at_two_timestamps": int(
                    any(n >= 2 for n in visits.values())
                ),
                "two_recurring_skills": int(sum(n >= 2 for n in visits.values()) >= 2),
                "observations_at_tied_timestamps": sum(
                    len(b) for b in blocks if len(b) > 1
                ),
                "future_skills": len(visits),
                "logged_probe_hits": len(ids & probes),
                "students_any_logged_probe": int(bool(ids & probes)),
                "logged_practice_hits": len(ids & practice),
                "students_any_logged_practice": int(bool(ids & practice)),
                "students_any_both_in_order": int(
                    any(
                        x[1] in practice and y[1] in probes and x[0] < y[0]
                        for x in future
                        if x[1] in practice
                        for y in future
                        if y[1] in probes
                    )
                ),
                "same_skill_practice_before_probe": int(
                    any(
                        x[2] == y[2] and x[0] < y[0]
                        for x in relevant
                        if x[1] in practice
                        for y in relevant
                        if y[1] in probes
                    )
                ),
                "probes": len(probes),
                "practice": len(practice),
                "multi_route_probes": sum(q in multi for q in probes),
                "multi_tag_probes": sum(len(tags[q]) > 1 for q in probes),
                "probes_linking_two_selected_skills": sum(
                    len(tags[q] & pool) > 1 for q in probes
                ),
                "any_linked_probe": int(any(len(tags[q] & pool) > 1 for q in probes)),
            }
        )
    assert counts["students"] == len(roster)
    out.mkdir(exist_ok=True, parents=True)
    (out / "T3_coverage.json").write_text(json.dumps(counts, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("cache", "raw", "production", "out"):
        p.add_argument(k, type=Path)
    coverage(**vars(p.parse_args()))
