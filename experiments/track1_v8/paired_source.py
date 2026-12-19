import json
from pathlib import Path

import sqlglot as sg

from sql_source import process, query

info, observations, lookup = process()
out = []
items = {}
for A, B in [(3, 4), (5, 6)]:
    assert info[A]["schema"] == info[B]["schema"]
    rows = []
    for x in info[A]["rows"] + info[B]["rows"]:
        if x not in rows:
            rows.append(x)
    print(A, len(rows))
    ref = {k: query(info[k]["sql"], k, rows, info[k]["schema"]) for k in (A, B)}
    items[A] = dict(rows=rows, expected=ref)
    for r in observations:
        k = r["task"]
        if k not in (A, B) or "behavior" not in r:
            continue
        st = lookup[r["id"], k, r["i"]]
        try:
            y = query(st, k, rows, info[k]["schema"])
        except (
            sg.errors.SqlglotError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
        ) as e:
            raise RuntimeError(r) from e
        out.append(
            dict(r, behavior="".join(str(int(a == b)) for a, b in zip(y, ref[k])))
        )
for p, v in [("paired_items", items), ("paired_records", out)]:
    Path(p + ".json").write_text(
        json.dumps(v, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    )
