"""Count distinct teaching routes in the original bank without selecting test cases."""

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from .workshop_math import transform
from .workshop_public import groups
from .workshop_records import timeline
from .workshop_study import support


def alternatives(entries):
    """Equivalent programs on the same target count once, even if cited twice."""
    by_claim = defaultdict(set)
    by_case = defaultdict(set)
    by_target = defaultdict(set)
    for x in entries:
        by_claim[x.citation].add(x.target)
        by_case[x.case].add(x.target)
        by_target[x.edge].add(transform(x.program))
    topic = any(len(v) > 1 for v in by_case.values())
    strategy = any(len(v) > 1 for v in by_target.values())
    return {
        "live": bool(entries),
        "several_learners": len(by_case) > 1,
        "class_targets": len({x.target for x in entries}) > 1,
        "same_claim_targets": any(len(v) > 1 for v in by_claim.values()),
        "same_learner_targets": topic,
        "same_target_programs": strategy,
        "learner_routes": topic or strategy,
    }


def coverage(topics):
    rows = []
    for topic in topics:
        frames = timeline(topic)
        n = max((len(c.record.turns) for c in topic.cases), default=0)
        counts = Counter({key: 0 for key in alternatives(())})
        for now in range(1, n + 1):
            counts.update(alternatives(frames.get(now, ())))
        rows.append(
            {
                "unit": topic.unit,
                "cases": len(topic.cases),
                "rounds": n,
                "capacity": support(frames)["free"],
                **counts,
            }
        )
    return {
        "questions": len(rows),
        "cases": sum(x["cases"] for x in rows),
        "rounds": sum(x["rounds"] for x in rows),
        "capacity": sum(x["capacity"] for x in rows),
        "availability": {
            k: {
                "questions": sum(r[k] > 0 for r in rows),
                "rounds": sum(r[k] for r in rows),
            }
            for k in alternatives(())
        },
        "by_question": rows,
    }


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("bank")
    parser.add_argument("out", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    topics, _ = groups(args.source, args.bank, args.limit)
    result = coverage(topics)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result["availability"])
