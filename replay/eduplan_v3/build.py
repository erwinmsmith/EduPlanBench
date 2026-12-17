"""Rebuild three private evaluation banks. No network. No answer fields in public objects."""

from __future__ import annotations
import gzip, hashlib, json, random, re
from collections import Counter, defaultdict
from pathlib import Path


C = json.loads(Path("design.json").read_text())


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def native_case(record):
    """Extract a single MathDial case, never join an Eedi answer to another problem."""
    fields = (
        "problem_text",
        "student_answer",
        "misconception",
        "remediation_reference",
    )
    if record.get("source") != "mathdial" or not all(
        isinstance(record.get(k), str) and record[k].strip() for k in fields
    ):
        return None
    public = {
        "question": record["problem_text"],
        "student_work": record["student_answer"],
    }
    reference = {
        "diagnosis": record["misconception"],
        "dialogue": record["remediation_reference"],
    }
    # Keep duplicate questions in the same partition. Inspect near-duplicates separately.
    group = digest(" ".join(public["question"].casefold().split()))
    return group, public, reference


src = Path("source")
base = Path("bank")
base.mkdir(exist_ok=True)


def rng(k):
    return random.Random(C["seed"] + k)


def clean(s):
    return " ".join(str(s).split())


def save(k, groups, meta):
    gen = rng(100 + k)
    for v in groups.values():
        gen.shuffle(v)
    selected = []
    n = C["n_main"]
    while len(selected) < n:
        keys = [g for g in sorted(groups) if groups[g]]
        gen.shuffle(keys)
        if not keys:
            raise RuntimeError("too few tasks")
        for g in keys:
            obj = groups[g].pop()
            obj.update(id=f"T{k}-{len(selected):04}", track=k, group=g)
            selected.append(obj)
            if len(selected) >= n:
                break
    assert len(set(x["unit"] for x in selected)) == n
    fp = base / f"T{k}.jsonl"
    fp.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in selected))
    meta.update(
        n=n,
        strata=dict(Counter(x["group"] for x in selected)),
        sha256=hashlib.sha256(fp.read_bytes()).hexdigest(),
    )
    (base / f"T{k}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print("T", k, meta, flush=True)


def build1():
    gen = rng(1)
    tasks = defaultdict(list)
    graphs = {}
    for f in sorted((src / "prerequisites").glob("*.json")):
        parents = defaultdict(set)
        for line in f.open():
            z = json.loads(line)
            if z["ground_truth"] == 1 and z["c1"] != z["c2"]:
                parents[z["c2"]].add(z["c1"])
        graphs[f.stem] = parents
    modes = [
        "Goal-to-Path",
        "Adaptive Replan",
        "Constraint Planning",
        "Retention Planning",
        "Long-context Memory",
    ]
    graph_sizes = {d: sum(map(len, p.values())) for d, p in graphs.items()}
    for d, parents in graphs.items():
        nodes = sorted(set(parents).union(*parents.values()))
        targets = sorted(parents)
        gen.shuffle(targets)
        count = 0
        for goal in targets:
            # A simple directed path in a labeled subgraph. Never fabricate edges.
            chain = [goal]
            while len(chain) < C["t1_chain"][1]:
                candidates = sorted(parents.get(chain[-1], set()) - set(chain))
                if not candidates:
                    break
                chain.append(gen.choice(candidates))
            if len(chain) < C["t1_chain"][0]:
                continue
            chain.reverse()
            mode = modes[count % 5]
            count += 1
            depth = len(chain)
            branches = []
            for j, x in enumerate(chain[1:], start=1):
                other = sorted(parents[x] - set(chain) - set(a for a, b in branches))
                if other and (len(branches) < 2):
                    branches.append((gen.choice(other), x))
            edges = list(zip(chain, chain[1:])) + branches
            required = sorted(set(chain) | {a for a, b in branches})
            extra = gen.sample(
                sorted(set(nodes) - set(required)),
                9 if mode == "Long-context Memory" else 3,
            )
            pool = required + extra
            gen.shuffle(pool)
            actions = [
                {"lesson": a, "requires": sorted(u for u, v in edges if v == a)}
                for a in pool
            ]
            # Alternative lesson for each required concept in removal scenarios.
            if mode == "Adaptive Replan":
                actions += [dict(x) for x in actions if x["lesson"] in required]
                gen.shuffle(actions)
            task = {
                "goal": goal,
                "catalog": actions,
                "public": {"subject": d, "mode": mode},
                "unit": digest(d + "|" + goal),
                "private": {"required": required},
            }
            when = gen.randint(1, max(1, depth // 2))
            if mode == "Adaptive Replan":
                # Only one of two alternatives disappears. Which one is hidden.
                affected = gen.choice(chain[when + 1 :])
                task["private"]["block"] = [
                    when,
                    gen.choice(
                        [i for i, a in enumerate(actions) if a["lesson"] == affected]
                    ),
                ]
            elif mode == "Retention Planning":
                task["private"]["recall_at"] = gen.randint(2, depth - 1)
                task["private"]["recall_concept"] = chain[0]
            elif mode == "Constraint Planning":
                task["private"]["limit"] = [when, len(required) + gen.randint(0, 2)]
            tasks[mode].append(task)
    save(
        1,
        tasks,
        {
            "labeled_edges": graph_sizes,
            "source": "MOOCCubeX positive ground_truth edges, induced lesson subgraphs",
            "eligible_by_type": {g: len(v) for g, v in tasks.items()},
        },
    )


def build2():
    gen = rng(2)
    tasks = defaultdict(list)
    native = {}
    for line in gzip.open(src / "mathdial_cases.jsonl.gz"):
        rec = native_case(json.loads(line))
        if not rec:
            continue
        group, view, ref = rec
        conv = ref["dialogue"].split("|EOM|")
        pairs = []
        for a, b in zip(conv, conv[1:]):
            if not a.startswith("Teacher:") or not b.startswith("Student:"):
                continue
            if "(generic)" in a or "(telling)" in a:
                continue
            move = clean(re.sub(r"^Teacher:\s*(?:\(\w+\))?", "", a))
            reply = clean(b[8:])
            if len(move) > 8 and reply and move not in {p[0] for p in pairs}:
                pairs.append((move, reply))
        if 3 <= len(pairs) <= C["max_dialogue_moves"]:
            if group not in native or len(native[group][2]) < len(pairs):
                native[group] = (view, clean(ref["diagnosis"]), pairs)
    keys = sorted(native)
    gen.shuffle(keys)
    # Decoys from a disjoint source pool. No reference label attached to a visible choice.
    split = len(keys) // 4
    decoys = sorted(set(native[key][1] for key in keys[:split]) - {""})
    for key in keys[split:]:
        v, diag, pairs = native[key]
        if not diag:
            continue
        wrong = gen.sample([x for x in decoys if x.casefold() != diag.casefold()], 3)
        choices = [{"diagnosis": s} for s in [diag] + wrong] + [
            {"tutor": p[0]} for p in pairs
        ]
        gen.shuffle(choices)
        order = [choices.index({"diagnosis": diag})] + [
            choices.index({"tutor": p[0]}) for p in pairs
        ]
        group = "Short" if len(pairs) <= 3 else "Medium" if len(pairs) <= 5 else "Long"
        tasks[group].append(
            dict(
                unit=key,
                goal="diagnose then sequence tutor turns",
                catalog=choices,
                public=v,
                private={"order": order, "replies": [p[1] for p in pairs]},
            )
        )
    save(
        2,
        tasks,
        {
            "eligible_question_groups": len(keys),
            "decoy_only_groups": split,
            "source": "MathDial native diagnosis and focus/probing pairs",
        },
    )


if __name__ == "__main__":
    import sys

    for k in sys.argv[1:]:
        globals()["build" + k]()
