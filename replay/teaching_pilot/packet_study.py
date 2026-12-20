"""Check teaching material release plans against raw MathDial tutor messages."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from construct_audit.dialogue import save

from .case_file import annotations
from .fading import lessons
from .joint_kt import paired
from .marked import policies
from .note_reader import read
from .packet_plan import audit


def contrasts(rows):
    methods = defaultdict(dict)
    for r in rows:
        methods[r["rubric"], r["state"], r["reader"]][r["problem"], r["session"]] = r
    for (rule, state, name), run in methods.items():
        for other, reader in dict.fromkeys(
            (
                (state, "early"),
                (state, "numbers"),
                (state, "punct"),
                (state, "numbers_flash"),
                (state, "flash_digits"),
                ("marked_numbers", "numbers"),
                ("marked_numbers", "numbers_flash"),
                ("marked_latest", name),
                ("marked_numbers", name),
                ("marked_hybrid", name),
                ("marked_sheet", name),
            )
        ):
            if (other, reader) == (state, name) or (rule, other, reader) not in methods:
                continue
            if state == "provided" and other != state:
                continue
            if state != "provided" and state != "marked_full":
                continue
            control = methods[rule, other, reader]
            for metric, den in (
                ("correct", "decisions"),
                ("unsafe", "decisions"),
                ("exact", "turns"),
                ("plan", "turns"),
                ("revisions", "required_changes"),
            ):
                diffs = defaultdict(list)
                for key, r in run.items():
                    if r[den]:
                        diffs[key[0]].append(
                            (r[metric] - control[key][metric]) / r[den]
                        )
                if len(diffs) > 1:
                    yield dict(
                        rubric=rule,
                        state=state,
                        reader=name,
                        comparison=other,
                        baseline=reader,
                        metric=metric,
                        problems=len(diffs),
                        **paired([fmean(v) for v in diffs.values()], 0.0),
                    )


def study(bank, source, out, archive=None):
    data = list(lessons(bank, source))
    authored = annotations(data)
    receipts = read(data, archive) if archive else None
    bounds = []
    scores = []
    selections = []
    for rule in ("relation", "value"):
        rows, details, examples = audit(
            data, authored, rule, policies(data, authored, rule), receipts
        )
        selections.extend(examples)
        bounds.extend(rows)
        scores.extend(details)
    out.mkdir(parents=True, exist_ok=True)
    save(out / "T2_packet_bounds.csv", bounds)
    save(out / "T2_packet.csv", scores)
    save(out / "T2_examples.csv", selections)
    save(out / "T2_packet_contrasts.csv", list(contrasts(scores)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("bank", "source", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--archive", type=Path)
    study(**vars(p.parse_args()))
