"""Estimate claim location and feedback type with entire problems held out."""

import re
from fractions import Fraction

import numpy as np

from .archive_reader import Reader
from .evidence_filter import signals
from .followup_text import digits, number, words
from .marked import sheets
from .worksheet import derive


def terms(text):
    return {
        w if w in ("means", "plus", "minus") else w.removesuffix("s")
        for w in words(text)
    }


def attributes(c, z, k, mode, marks=None):
    if mode not in ("digits", "form", "words"):
        raise ValueError(mode)
    name, op, *args = c["steps"][k]
    nums = digits(z)
    vals = derive(c["steps"])
    focus = number(vals[name])
    inputs = [number(vals[a] if isinstance(a, str) else a) for a in args]
    x = signals(c, ("", z), k, mode == "words")
    other = [number(v) for n, v in vals.items() if n != name]
    raw = c["draft"][k]
    try:
        previous = number(Fraction(str(raw).lstrip("!?")))
    except (ValueError, ZeroDivisionError):
        previous = None
    x.update(
        arity=str(len(nums)),
        one=len(nums) == 1,
        position=str(k),
        root=all(not isinstance(a, str) for a in args),
        target_first=nums[0] == focus,
        target_stated=nums[-1] == focus,
        other_result=nums[-1] in other,
        other_focus=any(n in nums for n in other),
        arguments=nums[:-1] == tuple(inputs),
        suffix=nums[-len(inputs) - 1 :] == (*inputs, focus),
        arguments_before=all(q in nums[:-1] for q in inputs),
        has_argument=any(q in nums for q in inputs),
        ends_argument=nums[-1] in inputs,
        repeats_draft=nums[-1] == previous,
        is_given=op == "given",
        unknown=nums[-1] not in [*inputs, *other, focus, previous],
    )
    if len(nums) >= 3:
        a, b, y = map(Fraction, nums[-3:])
        x.update(
            sum_ok=a + b == y,
            diff_ok=a - b == y,
            times_ok=a * b == y,
            ratio_ok=b * y == a and b != 0,
        )
    if marks is not None:
        _, status, changed = marks
        x.update(
            mark=status[k],
            revised=k in changed,
            only_changed=changed == {k},
            any_changes=bool(changed),
        )
    if mode == "digits":
        return x
    ops = re.findall(r"[-+=*/×÷%$()]|\bx\b", z)
    x.update(
        symbols=" ".join(ops),
        operation=op in ops,
        equal="=" in z,
        question="?" in z,
        formula=any(u in ops for u in ("+", "-", "*", "/", "x", "×", "÷")),
        length=str(len(words(z))),
        initial=words(z)[0] if words(z) else "",
    )
    if mode == "form":
        return x
    bag = terms(z)
    subject = terms(name)
    overlap = subject & bag
    x.update(
        subject=bool(overlap),
        all_terms=subject <= bag,
        other_subject=any(terms(n) & bag for n in vals if n != name),
        parent_subject=any(terms(a) & bag for a in args if isinstance(a, str)),
        reason=bool(
            bag
            & {
                "since",
                "because",
                "therefore",
                "so",
                "then",
                "by",
                "thus",
                "hence",
                "together",
                "means",
            }
        ),
        arithmetic=bool(
            bag
            & {
                "add",
                "added",
                "adding",
                "plus",
                "multiply",
                "multiplied",
                "divide",
                "divided",
                "dividing",
                "subtract",
                "subtracted",
                "minus",
                "time",
                "half",
                "difference",
                "double",
                "twice",
            }
        ),
        conclusion=bool(bag & {"total", "altogether", "answer", "finally"}),
        reporting=bool(
            bag
            & {
                "thought",
                "originally",
                "mistake",
                "forgot",
                "instead",
                "wrong",
                "initially",
            }
        ),
        query=bool(bag & {"question", "asked", "should", "need", "say"}),
    )
    x.update({"word_" + w: True for w in bag})
    # Interactions allow a result with a justification to be distinguished
    # from the same number merely restated as a conclusion.
    for cue in (
        "reason",
        "arithmetic",
        "conclusion",
        "subject",
        "formula",
        "equal",
        "reply_relation",
    ):
        if x.get(cue):
            x[cue + "_value"] = focus in nums
            x[cue + "_end"] = focus == nums[-1]
            x[cue + "_laststep"] = x["final"]
    return x


def infer(data, claims, mode, marked=False):
    rows = []
    result = {}
    for j, i, s, c, sp, _ in data:
        path = []
        result[j, i] = path
        for t, (line, m) in enumerate(zip(claims[j, i], sheets(c, sp, i), strict=True)):
            path.append([])
            for z, code in line:
                pos = len(path[t])
                path[t].append("-")
                for k in range(len(c["steps"])):
                    x = attributes(c, z, k, mode, m if marked else None)
                    y = code[1] if code.startswith(str(k)) else "-"
                    rows.append(((j, i, t, pos, k), x, y))
    for held in sorted({key[0] for key, _, _ in rows}):
        train = [(x, y, 1.0) for key, x, y in rows if key[0] != held]
        test = [(key, x) for key, x, y in rows if key[0] == held]
        if not test:
            continue
        reader = Reader.fit(train)
        probs = reader.model.predict_proba(
            reader.vector.transform([x for key, x in test])
        )
        labels = reader.model.classes_.tolist()
        base = labels.index("-")
        best = {}
        for (key, _), p in zip(test, probs, strict=True):
            j, i, t, pos, k = key
            chosen = int(np.argmax(p))
            odds = p[chosen] / p[base]
            if chosen != base and odds > best.get(key[:-1], 1):
                best[key[:-1]] = odds
                result[j, i][t][pos] = str(k) + labels[chosen]
    return result
