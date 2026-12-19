from collections import defaultdict

from core import dump, records
from extract import sha
from inventory import rows

raw = rows()
dates = sorted(set(x["submission_timestamp"] for x in raw))
dt = {s: i for i, s in enumerate(dates)}
ref = defaultdict(set)
for r in raw:
    ref[sha("prog8/" + r["student_id"])[:16], r["lab"]].add(
        dt[r["submission_timestamp"]]
    )
timeline = [sorted(ref[r["id"], r["lab"]])[r["i"]] for r in records]
dump("rank", timeline)
