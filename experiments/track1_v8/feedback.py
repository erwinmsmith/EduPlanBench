"""Map delivered test examples into evidence that a teacher can check independently."""

import ast
import math
import re
from collections import Counter, defaultdict
from decimal import Decimal as D

from core import dump, records, save


def parse(f, t):
    t = t.replace("expected_output:", "Expected output:").replace(
        "should return", "Expected output:"
    )
    if "=>" in t and t.strip().startswith("["):
        a, b = t.split("=>")
        return [ast.literal_eval(a.strip())], ast.literal_eval(b.strip())
    if re.match("^(prices|first_names|scores|words) *=", t):
        parts = re.split("(?:expected_output *=|Expected:)", t)
        if len(parts) == 2:
            vals = [ast.literal_eval(x.value) for x in ast.parse(parts[0].strip()).body]
            return vals, ast.literal_eval(parts[1].strip())
    if t.count("print(is_prime(") > 1:
        return None
    w = re.search(r"\b" + re.escape(f) + r"\s*\(", t)
    if not w:
        return
    for m in re.finditer(r"\)", t[w.end() :]):
        e = w.end() + m.end()
        try:
            root = ast.parse(t[w.start() : e], mode="eval").body
            if not isinstance(root, ast.Call) or root.keywords:
                continue
            args = [ast.literal_eval(a) for a in root.args]
        except (SyntaxError, ValueError):
            continue
        remain = (
            re.sub(
                r"^[\s)\x60#:=\->]*(?:(?:expected\s*)?(?:output|result)\s*(?:is)?[\s:=\->]*)?",
                "",
                t[e:],
                flags=re.I,
            )
            .strip()
            .strip("`")
        )
        try:
            return args, ast.literal_eval(remain)
        except (ValueError, SyntaxError):
            return


def answer(f, args):
    x = args[0]
    if f == "count_strings":
        return sum(len(s) >= args[1] for s in x)
    if f == "is_prime":
        return x > 1 and all(x % i for i in range(2, math.isqrt(x) + 1))
    if f == "is_zigzag":
        return all(a < b > c or a > b < c for a, b, c in zip(x, x[1:], x[2:]))
    if f == "get_names":
        return [a + " " + b for a in x for b in args[1]]
    if f == "average_scores":

        def grade(seq):
            return float(
                sum(
                    D(str(a))
                    * (D("1"), D("0.9"), D("0.75"), D("0.5"), D("0"))[min(4, b)]
                    for a, b in seq
                )
                / len(seq)
            )

        return [grade(seq) for seq in x]
    if f == "average_prices":
        out = defaultdict(list)
        for k, v in x:
            out[k].append(D(str(v)))
        return {k: float(sum(v) / len(v)) for k, v in out.items()}
    if f == "count_words":
        return dict(Counter(x))
    if f == "count_bigrams":
        return dict(Counter(zip(x, x[1:])))
    raise ValueError(f)


def status(a, b):
    if a == b:
        return "same"
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        if all(round(a[k], 2) == round(v, 2) for k, v in b.items()):
            return "rounded"
    if (
        isinstance(a, list)
        and isinstance(b, list)
        and len(a) == len(b)
        and all(type(v) in (int, float) for v in a + b)
    ):
        if all(round(x, 2) == y for x, y in zip(a, b)):
            return "rounded"
    return "mismatch"


def main():
    from extract import sha
    from inventory import rows

    source = {
        sha(t["ai_feedback_text"]): t["ai_feedback_text"]
        for t in rows()
        if t["ai_feedback_type"] == "tc" and t["ai_feedback_text"]
    }
    text = {k[:20]: v for k, v in source.items()}
    out = []
    d = {}
    for r in records:
        if r["arm"] != "tc" or not r["feedback"]:
            continue
        k = r["feedback"]
        f = r["fn"]
        p = parse(f, text[k])
        state = "unparsed"
        if f == "is_prime" and text[k].count("print(is_prime(") > 1:
            cases = [parse(f, s) for s in text[k].strip().splitlines() if s.strip()]
            state = "same" if all(answer(f, a) == b for a, b in cases) else "mismatch"
            d[k] = dict(
                problem=f, multi=[(repr(a), repr(b)) for a, b in cases], result=state
            )
        elif p:
            args, y = p
            try:
                true = answer(f, args)
                state = status(true, y)
                d[k] = dict(
                    problem=f,
                    arguments=repr(args),
                    expected=repr(y),
                    reference=repr(true),
                    result=state,
                )
            except (ValueError, TypeError, IndexError, ZeroDivisionError):
                state = "unknown"
        out.append(
            dict(id=r["id"], lab=r["lab"], fn=f, i=r["i"], feedback=k, result=state)
        )
        if state in ["unparsed", "unknown"]:
            print(f, state, text[k][:125])
    save("checked_feedback", out)
    dump("example_values", d)
    print(
        len(out),
        Counter(x["result"] for x in out),
        Counter((x["fn"], x["result"]) for x in out),
    )


if __name__ == "__main__":
    main()
