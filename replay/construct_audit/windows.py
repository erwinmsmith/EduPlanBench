"""Count chronological decision opportunities without looking at any future marks."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

from .dialogue import save
from .signals import Plain, boundary, sha


def support(seq):
    # Materialize each group in place, since itertools shares the source.
    waves = [{r[2] for r in rows} for _, rows in groupby(seq, key=lambda r: r[0])]
    seen = Counter()
    pending = Counter(k for wave in waves for k in wave)
    recurring = sum(n > 1 for n in pending.values())
    triple = sum(n > 2 for n in pending.values())
    competing = 0
    for wave in waves:
        pending.subtract(wave)
        seen.update(wave)
        if sum(seen[k] > 0 and pending[k] > 0 for k in seen) >= 2:
            competing += 1
    return {
        "students": 1,
        "questions": len(seq),
        "one_return": int(recurring > 0),
        "two_recurring": int(recurring >= 2),
        "three_visits": int(triple > 0),
        "overlapping": int(competing > 0),
        "repeated_decisions": int(competing >= 2),
        "decision_gaps": competing,
    }


def study(cache, production, old, out):
    folder = production / "art"
    bank = {t["key"]: t for t in json.loads((folder / "T3.json").read_text())}
    known = {tuple(x) for x in json.loads((folder / "items.json").read_text())["items"]}
    with cache.open("rb") as f:
        db = Plain(f).load()
    old_ids = {json.loads(row)["unit"] for row in old.read_text().splitlines()}
    results = defaultdict(Counter)
    for uid, seq in db.items():
        key = sha("kt4-student|" + uid)
        if (
            int(sha("v2-raw-locked|" + uid)[:16], 16) % 5 != 4
            or sha("raw-XES-split|" + uid) in old_ids
        ):
            continue
        label = "panel" if key in bank else "other_fold4"
        # Use no post-prefix grades for eligibility. New skills can enter on
        # first exposure. The last assessment cannot itself open another gap.
        available = [r for r in seq[boundary(seq, 40) :] if (r[2], r[1]) in known]
        results[label + "_after_stratification"].update(support(available))
        if key not in bank:
            continue
        t = bank[key]
        fixed = {k["k"] for k in t["kcs"]}
        cut = boundary(seq, 150)
        hist = {k for _, q, k, _ in seq[boundary(seq, 40) : cut] if (k, q) in known}
        assert fixed <= hist
        for label, skills in [("original_12", fixed), ("prefix_supported", hist)]:
            results[label].update(
                support(
                    [r for r in seq[cut:] if r[2] in skills and (r[2], r[1]) in known]
                )
            )
    out.mkdir(parents=True, exist_ok=True)
    save(out / "T3_windows.csv", [dict(scope=k, **v) for k, v in results.items()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("cache", "production", "old", "out"):
        parser.add_argument(k, type=Path)
    study(**vars(parser.parse_args()))
