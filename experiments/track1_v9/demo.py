"""Local demonstration. Pick a real erroneous primality hint, never a student ID."""

import json
from itertools import product
from pathlib import Path

from ordering import search
from paired_lab import combined, pair, source
from study import read_json


def example():
    tests = read_json("class_tests")["is_prime"]
    reviews = read_json("example_values")
    for k, fold, users, peers, _, _ in source():
        if k != "is_prime":
            continue
        for seq in users.values():
            for i, (a, b, p) in enumerate(seq):
                review = reviews.get(a["feedback"], {})
                if not (
                    review.get("arguments") == "[1]"
                    and review.get("expected") == "True"
                    and review.get("result") == "mismatch"
                ):
                    continue
                t = combined([x[2] for x in seq], [x[2] for x in peers])
                best, static, order, pick = search(t)
                records = []
                for (j, (r, s, x)), (h, (_, _, y)) in product(
                    enumerate(seq), enumerate(peers)
                ):
                    key = pair(x, y)
                    records.append(
                        dict(
                            own=j,
                            peer=h,
                            values=key,
                            dynamic=t.trace(key),
                            fixed=t.trace(key, order, pick),
                        )
                    )
                return dict(
                    cases=records,
                    tests=tests,
                    initial=i,
                    own=len(seq),
                    peers=len(peers),
                    optimal=best,
                    fixed=static,
                    order=order,
                    patterns=len(t.bank),
                )
    raise ValueError("No such classroom example")


if __name__ == "__main__":
    page = Path(__file__).with_name("demo.html.in").read_text()
    data = json.dumps(example(), ensure_ascii=False).replace("<", "\\u003c")
    Path("review.html").write_text(page.replace("/*PAYLOAD*/", data))
