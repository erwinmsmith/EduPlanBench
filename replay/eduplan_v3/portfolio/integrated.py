"""Follow-up on the assessed catalog. Separate elapsed playback from topic coverage."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from .audit import fingerprint, prepare, write
from .core import Materials, remember
from .edit import Editor, duration, references, verify
from .source import bank, load, ranges


def local_options(choices):
    by_topic = defaultdict(set)
    for x, a, b in choices:
        by_topic[x].add((a, b))
    return {x: frozenset(links) for x, links in by_topic.items()}


def witness(library, edit):
    return {
        "ms": duration(edit.clips),
        "clips": [(b, library.items[b]["name"], lo, hi) for b, lo, hi in edit.clips],
        "assignment": edit.assignment,
        "possible": {x: sorted(v) for x, v in edit.possible.items()},
    }


def study(task, catalog, episodes, changes, rows, *, whole):
    lib = Materials(catalog, "assessed")
    goal = task["goal"]
    editor = Editor(lib, goal, whole=whole)
    identical = {}
    profiles = {}
    result = Counter(linked=int(bool(lib.sources)))
    for n, episode in enumerate(episodes):
        env, i = prepare(task, lib)
        history = {}
        recent = {}
        retained = {}
        prior = None
        any_active = False
        any_switch = False
        last = None
        first_day = None
        for day, obs in episode["series"]:
            delta = lib.observe(obs)
            if not delta:
                continue
            if first_day is None:
                first_day = day
            view = env.reveal(day, delta)
            history = remember(history, view)
            for a, cues in view.items():
                for x in cues:
                    recent[x, a] = day
            legal = lib.choices(history)
            edit = editor.solve(legal)
            status = env.submit_lesson(
                i, edit.clips, references(legal, edit), whole=whole
            )
            if status != ("progress" if legal else "unsupported"):
                raise RuntimeError(status)
            if not legal:
                result["empty"] += 1
                retained = {}
                prior = None
                last = None
                continue
            any_active = True
            options = local_options(legal)
            age = max(
                min(day - recent[x, a] for a, b in links)
                for x, links in options.items()
            )
            key = fingerprint(view)
            if key in identical:
                number, topics, common = identical[key]
                identical[key] = (number + 1, topics | options.keys(), common & legal)
            else:
                identical[key] = (1, set(options), set(legal))
            changed = []
            repeat = []
            for x, links in options.items():
                key = x, links
                if key not in profiles:
                    profiles[key] = [1, edit.possible[x]]
                else:
                    count, common = profiles[key]
                    profiles[key] = [count + 1, common & edit.possible[x]]
                if prior and prior[1].get(x) == links:
                    repeat.append(x)
                    if edit.possible[x].isdisjoint(prior[2].possible[x]):
                        # Cross-check the tie certificate by explicitly forcing each individual case.
                        for choices, solution in ((prior[3], prior[2]), (legal, edit)):
                            ties = {
                                b
                                for a, b in links
                                if duration(editor.solve(choices, keep={x: b}).clips)
                                == duration(solution.clips)
                            }
                            if ties != solution.possible[x]:
                                raise RuntimeError("Invalid all-ties witness")
                        changed.append(x)
            if changed:
                any_switch = True
                changes.append(
                    {
                        "tid": task["id"],
                        "goal": goal,
                        "episode": n,
                        "gap": day - prior[0],
                        "changed": sorted(changed),
                        "options": {x: sorted(options[x]) for x in sorted(changed)},
                        "before": witness(lib, prior[2]),
                        "after": witness(lib, edit),
                    }
                )
            current = {x for x, a, b in legal if x in view.get(a, {})}
            selected = editor.solve(legal, keep=retained)
            retained = selected.assignment
            counter = Counter(
                active=1,
                topics=len(options),
                current=len(current),
                older=int(len(current) < len(options)),
                returning=int(bool(recent and day > first_day)),
                adjacent=int(bool(prior)),
                same_local=len(repeat),
                same_dates=int(bool(repeat)),
                switches=len(changed),
                switch_dates=int(bool(changed)),
                exact_ms=duration(edit.clips),
            )
            for policy, plan in (
                ("nearest", editor.solve(legal, strategy="nearest")),
                ("greedy", editor.solve(legal, strategy="greedy")),
                ("retain", selected),
            ):
                if not verify(
                    lib,
                    goal,
                    env.options(),
                    plan.clips,
                    references(legal, plan),
                    whole=whole,
                ):
                    raise RuntimeError("Unverified cover")
                ms = duration(plan.clips)
                if ms < counter["exact_ms"]:
                    raise RuntimeError("Non-minimal solution")
                counter[policy + "_ms"] = ms
                counter[policy + "_excess"] = int(ms > counter["exact_ms"])
            prior = day, options, edit, legal
            last = counter
            result.update(counter)
            rows.append(
                dict(
                    tid=task["id"],
                    episode=n,
                    day=day - first_day,
                    recall_days=age,
                    **counter,
                )
            )
        result["positive_episodes"] += int(any_active)
        result["switch_episodes"] += int(any_switch)
        if last:
            for k in (
                "active",
                "topics",
                "exact_ms",
                "nearest_ms",
                "greedy_ms",
                "retain_ms",
            ):
                result["last_" + k] += last[k]
    result["ambiguous_today"] = sum(n > 1 for n, topics, common in identical.values())
    result["incompatible_today"] = sum(
        {x for x, a, b in common} != topics for n, topics, common in identical.values()
    )
    result["repeat_keys"] = sum(n > 1 for n, common in profiles.values())
    result["no_common_case"] = sum(not common for n, common in profiles.values())
    result["usable_goals"] = int(result["active"] > 0)
    result["switch_goals"] = int(result["switch_dates"] > 0)
    return result


def concentration(data, rows):
    # The row grouping stays with the evaluator. No grouping key enters the observation.
    identifiers = [i for i, count in enumerate(data["groups"]) for _ in range(count)]
    index = defaultdict(list)
    for episode, key in zip(data["episodes"], identifiers, strict=True):
        index[episode["tid"]].append(key)

    def counts(field):
        return Counter(index[r["tid"]][r["episode"]] for r in rows if r[field])

    active = counts("active")
    recall = counts("older")
    shifts = counts("switch_dates")
    age = [r["recall_days"] for r in rows if r["recall_days"]]
    return {
        "active_records": len(active),
        "recall_records": len(recall),
        "switch_records": len(shifts),
        "top_record_days": max(active.values(), default=0),
        "top_record_recall": max(recall.values(), default=0),
        "median_positive_age": median(age) if age else 0,
    }


def evaluate(path, tasks, catalog, whole):
    mode = "whole" if whole else "integrated"
    reports = []
    for split in ranges():
        data = load(path, split)
        folder = path / (split + "_" + mode)
        folder.mkdir(exist_ok=True)
        by_goal = defaultdict(list)
        for e in data["episodes"]:
            by_goal[e["tid"]].append(e)
        goals = []
        changes = []
        rows = []
        total = Counter()
        for tid, task in tasks.items():
            stats = (
                study(task, catalog[tid], by_goal[tid], changes, rows, whole=whole)
                if tid in catalog
                else Counter()
            )
            total.update(stats)
            goals.append(
                dict(
                    tid=tid,
                    subject=task["public"]["subject"],
                    goal=task["goal"],
                    **stats,
                )
            )
        write(folder / "trace.csv", rows)
        write(folder / "goals.csv", goals)
        (folder / "changes.json").write_text(
            json.dumps(changes, indent=1, ensure_ascii=False) + "\n"
        )
        reports.append(
            dict(
                split=split,
                rows=data["rows"],
                targets=len(tasks),
                max_age=max((r["recall_days"] for r in rows), default=0),
                **concentration(data, rows),
                **total,
            )
        )
        print(reports[-1], flush=True)
    write(path / (mode + ".csv"), reports)


def run(path):
    tasks = bank()
    catalog = load(path, "catalog")
    for whole in (False, True):
        evaluate(path, tasks, catalog, whole)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    run(parser.parse_args().path)
