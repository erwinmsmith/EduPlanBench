"""Compare learner-specific reviews under matched evidence access."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from construct_audit.dialogue import save

from .archive_reader import File, fit, match, orders, proof_scores, suggest, verify
from .case_file import CaseFile, annotations, grade, parents, targets
from .fading import lessons
from .joint_kt import paired
from .portfolio_flash import predictions, replay


def evaluate(s, c, row, truth, plan, reads):
    """Play each binding handoff. A malformed plan still has a diagnostic score."""
    env = CaseFile(s, c, row, truth)
    for t in reads:
        env.read(t)
    raw = grade(plan, truth, parents(c))
    for k, (kind, source) in plan.items():
        try:
            env.assign(k, kind, source)
        except ValueError:
            return raw
    if len(env.worksheet()) != len(truth) or env.score() != raw:
        raise ValueError("Grading mismatch")
    return raw


def contrasts(results):
    """Pair by problem, averaging all its original review steps and sessions."""
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in results:
        for metric in ("correct", "grounded"):
            groups[row["rubric"], metric][row["method"]][row["problem"]].append(
                row[metric]
            )
    for (rubric, metric), methods in groups.items():
        scores = {
            k: [sum(g[p]) / len(g[p]) for p in sorted(g)] for k, g in methods.items()
        }
        for policy in ("flash_full", "text_flash_check", "flash_staged", "text_all"):
            if policy not in scores:
                continue
            for reference, v in scores.items():
                if reference != policy:
                    yield dict(
                        rubric=rubric,
                        metric=metric,
                        policy=policy,
                        reference=reference,
                        problems=len(v),
                        **paired(scores[policy], v),
                    )


def study(bank, source, out, archive=None, lookups=None):
    data = list(lessons(bank, source))
    anchors = annotations(data)
    hypotheses = predictions(data, archive) if archive else None
    sessions = replay(data, archive, lookups) if lookups else {}
    results = []
    curves = []
    axes = []
    for rubric in ("relation", "value"):
        truth = [
            targets(c, spec, row, i, anchors[j, i], rubric)
            for j, i, s, c, spec, row in data
        ]
        for n, (j, i, s, c, spec, row) in enumerate(data):
            answer = truth[n]
            links = parents(c)
            for k, (kind, sources) in answer.items():
                axes.append(
                    {
                        "problem": j,
                        "session": i,
                        "rubric": rubric,
                        "assumption": int("assumption" in c),
                        "step": k,
                        "activity": kind,
                        "earlier": int(
                            bool(sources) and len(s.turns) - 1 not in sources
                        ),
                        "sources": len(sources),
                        "parents": len(links[k]),
                        "possible": sum(answer[a][0] == "reuse" for a in links[k]),
                    }
                )
        plans = [{} for _ in data]
        for name, semantics in (("number", False), ("text", True)):
            files = [File(j, i, c, s.turns, semantics) for j, i, s, c, *_ in data]
            for extra in (False, True):
                if extra and not hypotheses:
                    continue
                candidate = verify(
                    files,
                    truth,
                    hypotheses if extra else None,
                    "full" if semantics else "numbers",
                )
                for n, plan in enumerate(candidate):
                    plans[n][name + ("_flash_check" if extra else "_check")] = plan
            for problem in sorted({f.problem for f in files}):
                model, shown, hidden, recent = fit(files, truth, anchors, problem)
                for n, f in enumerate(files):
                    if f.problem != problem:
                        continue
                    _, _, s, c, _, row = data[n]
                    scores = proof_scores(f, shown, hidden)
                    plans[n][name + "_last"] = suggest(
                        f, recent, scores, [{f.end}], False
                    )[0]
                    for order, seq in orders(f, scores):
                        opened = [{f.end, *seq[:h]} for h in range(f.end + 1)]
                        schedules = suggest(f, model, scores, opened)
                        if order == "newest":
                            plans[n][name + "_index"] = schedules[0]
                            plans[n][name + "_all"] = schedules[-1]
                        for h, plan in enumerate(schedules):
                            graded = evaluate(s, c, row, truth[n], plan, seq[:h])
                            totals = Counter()
                            for a in graded.values():
                                totals.update(
                                    {k: v for k, v in a.items() if type(v) is int}
                                )
                            curves.append(
                                dict(
                                    problem=problem,
                                    session=f.session,
                                    rubric=rubric,
                                    view=name,
                                    order=order,
                                    reads=h,
                                    available=f.end,
                                    goals=len(graded),
                                    **totals,
                                )
                            )
        for n, (j, i, s, c, spec, row) in enumerate(data):
            expected = truth[n]
            plans[n]["match"] = match(c, s.turns)
            plans[n]["always_transfer"] = {k: ("transfer", -1) for k in expected}
            plans[n]["always_reuse"] = {
                k: ("reuse", len(s.turns) - 1) for k in expected
            }
            if hypotheses:
                for mode in ("numbers", "full", "latest", "teacher_latest"):
                    plans[n]["flash_" + mode] = {
                        k: hypotheses[j, i, k, mode] for k in expected
                    }
            methods = sessions[j, i, next(iter(expected))].keys() if sessions else ()
            for tag in methods:
                plans[n][tag] = {k: sessions[j, i, k][tag][0] for k in expected}
            for name, plan in plans[n].items():
                seen = (
                    ()
                    if name.endswith(("last", "latest", "_index"))
                    or name.startswith("always")
                    else range(len(s.turns) - 1)
                )
                # Interactive runs are single-step requests. Rebuild each actual
                # sequence via replay() and grade the combined worksheet afterwards.
                if name in methods:
                    seen = ()
                scores = evaluate(s, c, row, expected, plan, seen)
                for k, a in scores.items():
                    results.append(
                        dict(
                            problem=j,
                            session=i,
                            step=k,
                            assumption=int("assumption" in c),
                            rubric=rubric,
                            method=name,
                            reads=sessions[j, i, k][name][1]
                            if name in methods
                            else len(seen),
                            read_error=int(
                                name in methods and sessions[j, i, k][name][2]
                            ),
                            available=len(s.turns) - 1,
                            invalid=int(
                                plan[k][0] == "invalid"
                                or (
                                    plan[k][0] in ("reuse", "contrast")
                                    and not 0 <= plan[k][1] < len(s.turns)
                                )
                            ),
                            **a,
                        )
                    )
    out.mkdir(parents=True, exist_ok=True)
    save(out / "T2_lesson.csv", results)
    save(out / "T2_evidence.csv", axes)
    save(out / "T2_search.csv", curves)
    save(out / "T2_contrasts.csv", list(contrasts(results)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("bank", "source", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--archive", type=Path)
    p.add_argument("--lookups", type=Path)
    study(**vars(p.parse_args()))
