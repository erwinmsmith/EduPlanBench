"""Read public archives without importing student programs. IDs and identifiers are pseudonymized for replay."""

import ast
import hashlib
import json
import re
import warnings
from collections import Counter, defaultdict
from pathlib import Path

from inventory import read, root, rows, z

sha = lambda x: hashlib.sha256(x.encode()).hexdigest()


def version(s):
    if not s.strip():
        return ""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return sha(ast.dump(ast.parse(s)))[:24]
    except SyntaxError:
        return "raw" + sha(s)[:24]


def source(lab):
    return read(
        next(
            p[len(root) :]
            for p in z.namelist()
            if "autograders/" + lab + "_" in p and p.endswith("/test.py")
        )
    )


def make():
    assert z.comment.decode() == "e020c7c013187dba7b4130991eadc539d115526a"
    raw = rows()
    d = defaultdict(list)
    codes = {}
    labnames = {"lab03", "lab05", "lab06", "lab07"}
    samples = Counter()
    for r in raw:
        if r["lab"] not in labnames:
            continue
        assert r["consented"] == "True"
        d[r["student_id"], r["lab"]].append(r)
    output = []
    checks = Counter()
    for (student, l), items in sorted(d.items(), key=lambda k: sha(k[0][0] + k[0][1])):
        dates = sorted(set(r["submission_timestamp"] for r in items))
        pid = sha("prog8/" + student)[:16]
        for t in sorted(items, key=lambda r: r["submission_timestamp"]):
            i = dates.index(t["submission_timestamp"])
            k = t["function_name"]
            s = t["code_snippet"]
            fb = t["ai_feedback_text"]
            mask = t["testcase_mask"]
            assert not fb or t["ai_feedback_type"] != "no_feedback"
            v = json.loads(mask) if mask else []
            assert set(v) <= {0, 1}
            if len(v) == 10:
                assert int(t["status"] == "passed") == min(v)
            if len(v) == 10 and s:
                samples[l] += 1
            loc = "all_labs/" + l + "/" + student + "/" + dates[i] + "/"
            if root + loc + "results.json" in z.NameToInfo:
                results = json.loads(read(loc + "results.json"))
                tests = [r for r in results["tests"] if r["name"] == t["test_name"]]
                if len(tests) == 1:
                    r = tests[0]
                    assert r["status"] == t["status"]
                    o = r["output"]
                    checks[l, "result"] += 1
                    if fb:
                        checks[l, "fb in output", fb.strip() in o] += 1
                    if len(v) == 10:
                        obs = re.findall(r"Test case (\d+) (passed|failed)", o)
                        checks[
                            l,
                            "mask",
                            tuple((int(n), int(y == "passed")) for n, y in obs[:10])
                            == tuple(enumerate(v, 1)),
                        ] += 1
            u = dict(
                id=pid,
                lab=l,
                fn=k,
                i=i,
                arm=t["ai_feedback_type"],
                feedback=sha(fb)[:20] if fb else "",
                pass_all=t["status"] == "passed",
                behavior="".join(map(str, v)),
                code=version(s),
                raw=sha(s)[:24] if s else "",
                changed=t["function_changed"],
            )
            codes[pid, l, i, k] = t
            output.append(u)
    assert len(output) == len(codes)
    print("source verification", checks)
    print("usable", samples)
    Path("records.json").write_text(json.dumps(output, separators=(",", ":")))
    return output, codes


if __name__ == "__main__":
    make()
