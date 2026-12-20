"""Prefix classifiers and an event-driven Flash control. Hold out whole problems."""

import json

from .archive_reader import File, Reader
from .case_file import Work
from .dispatch import initial
from .exchange_flash import inputs, parse
from .fading import opening
from .followup_text import digits


class AllSteps(File):
    @property
    def agenda(self):
        return tuple(range(len(self.case["steps"])))


def features(data, mode):
    if mode not in ("full", "latest", "numbers", "hybrid"):
        raise ValueError(mode)
    for j, i, s, c, _, _ in data:
        for t in range(len(s.turns)):
            seq = s.turns[: t + 1]
            if mode == "latest":
                seq = seq[-1:]
            if mode == "hybrid":
                seq = tuple((q, " ".join(digits(y))) for q, y in seq[:-1]) + tuple(
                    seq[-1:]
                )
            f = AllSteps(j, i, c, seq, mode != "numbers")
            for k in f.agenda:
                attr = f.attributes(k, set(range(len(seq))), True)
                attr["date"] = t
                yield (j, i, t, k), attr


def fitted(data, labels, mode):
    # The same public features drive the activity and source selectors.
    obs = list(features(data, mode))
    actions = {}
    for held in sorted({key[0] for key, x in obs}):
        train = [
            (x, labels[j, i][t][k][0], 1.0) for (j, i, t, k), x in obs if j != held
        ]
        test = [r for r in obs if r[0][0] == held]
        model = Reader.fit(train)
        for (key, x), decision in zip(
            test, model.predict([x for _, x in test]), strict=True
        ):
            actions[key] = str(decision)
    for j, i, s, c, _, _ in data:
        # Source control shared by all fitted variants. Use the first visible
        # appearance of the result for a worked example or an instructor hint.
        from .followup_text import number
        from .worksheet import derive

        values = [number(x) for x in derive(c["steps"]).values()]
        draft = initial(c)
        path = []
        for t in range(len(s.turns)):
            notes = []
            for k, key in enumerate(values):
                kind = actions[j, i, t, k]
                date = -1
                if kind in ("reuse", "contrast", "transfer") and not (
                    kind == "reuse" and draft[k][0] == "reuse"
                ):
                    col = int(kind != "transfer")
                    start = t if mode == "latest" else 0
                    date = next(
                        (
                            d
                            for d in range(start, t + 1)
                            if key in digits(s.turns[d][col])
                        ),
                        t,
                    )
                notes.append((kind, date))
            path.append(tuple(notes))
        yield path


def event_control(data, archive):
    """Reassemble exact one-exchange receipts, with no additional requests."""
    rows = [json.loads(x) for x in archive.read_text().splitlines()]
    answers = {r["key"]: r["answer"] for r in rows}
    keys = {key: h for key, h, _ in inputs(data)}
    if (
        len(answers) != len(rows)
        or set(answers) != set(keys.values())
        or any(r["model"] != "deepseek-flash" for r in rows)
    ):
        raise ValueError("Mismatched one-exchange archive")
    for j, i, s, c, _, _ in data:
        paths = {}
        for mode in ("full", "numbers"):
            moves = [
                parse(answers[keys[j, i, mode, t]], len(c["steps"]))
                for t in range(len(s.turns))
            ]
            for memory in ("now", "trace"):
                path = []
                for t, move in enumerate(moves):
                    if not t or memory == "now":
                        state = [
                            Work(v, current={-1} if v == "clear" else set())
                            for v in opening(c)
                        ]
                        helped = {}
                    if move is None:
                        path.append(None)
                        continue
                    shown, edits = move
                    changes = dict(edits)
                    notes = []
                    for k, w in enumerate(state):
                        if k in shown:
                            helped.setdefault(k, t)
                        # This extractor has no explanation field. It treats
                        # an actual correct update as candidate independent work.
                        action = changes.get(k, "keep")
                        w.observe(t, k in shown, action, action == "clear")
                        kind, dates = w.target()
                        date = (
                            helped[k] if kind == "transfer" else min(dates, default=-1)
                        )
                        notes.append((kind, date))
                    path.append(tuple(notes))
                paths["event_" + mode + "_" + memory] = path
        yield paths
