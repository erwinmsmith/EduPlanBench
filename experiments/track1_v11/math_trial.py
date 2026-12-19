"""ASSISTments v1. Build predictions before opening the target math practice."""

from zipfile import ZipFile

import numpy as np
import pandas as pd

from evaluate import arm_differences, by_arm, compare, estimate

TARGET = "PSA2KNM"
GATE = 1352945
GUIDES = (1277136, 1390194)
MESSAGES = {1356358: 1, 1356360: 2}
POST = (1221518, 1221527)
YEARS = ["v1_16_17", "v1_17_18", "v1_18_19", "v1_19_20"]
ACTIONS = ("practice", "graphic", "video")
COLUMNS = [
    "problem_log_id",
    "assignment_id",
    "teacher_id",
    "user_id",
    "academic_year",
    "psa_id",
    "problem_id",
    "section_names",
    "problem_log_start_time",
    "problem_log_end_time",
    "answer_text",
    "continuous_score",
    "first_action",
    "attempt_count",
    "hint_count",
]


def read(path):
    with ZipFile(path) as archive:
        files = [
            p
            for p in archive.namelist()
            if "raw0.2/motivational_v1" in p and p.endswith(".csv")
        ]
        if len(files) != 2:
            raise ValueError("Unexpected version")
        d = pd.concat(
            [pd.read_csv(archive.open(p), dtype=str, usecols=COLUMNS) for p in files],
            ignore_index=True,
        )
    for name in [
        "problem_id",
        "problem_log_id",
        "first_action",
        "attempt_count",
        "hint_count",
        "continuous_score",
    ]:
        d[name] = pd.to_numeric(d[name])
    d["start"] = pd.to_datetime(d.problem_log_start_time, format="mixed")
    d["end"] = pd.to_datetime(d.problem_log_end_time, format="mixed")
    if (
        d.problem_log_id.duplicated().any()
        or d.start.gt(d.end).any()
        or d[["start", "end", "user_id", "assignment_id"]].isna().any().any()
    ):
        raise ValueError("Invalid event key or time")
    d["pass_check"] = d.problem_id.eq(GATE) & d.pop("answer_text").str.lower().eq("wpi")
    d["independent"] = (
        d.continuous_score.eq(1)
        & d.attempt_count.eq(1)
        & d.hint_count.eq(0)
        & d.first_action.eq(0)
    ).astype(int)
    d["helped"] = d.hint_count.gt(0).astype(int)
    return d.sort_values(["start", "problem_log_id"])


def targets(d):
    """First assignment only. No global, retrospective author-assigned treatment flags."""
    t = d[d.psa_id == TARGET]
    first = t.drop_duplicates("user_id")
    cohort = first[first.academic_year.isin(YEARS)]
    x = t.merge(
        cohort[["user_id", "assignment_id"]],
        on=["user_id", "assignment_id"],
        how="inner",
    ).sort_values(["start", "problem_log_id"])
    gate = x[x.problem_id == GATE].drop_duplicates("user_id")
    passed = gate[gate.pass_check].set_index("user_id")
    branch = (
        x[~x.problem_id.isin((*GUIDES, GATE))]
        .drop_duplicates("user_id")
        .set_index("user_id")
    )
    arm = branch.problem_id.map(MESSAGES)
    arm.loc[branch.section_names.str.contains("Skill Builder", regex=False)] = 0
    ok = passed.index.intersection(branch.index)
    admissible = branch.loc[ok, "start"].ge(passed.loc[ok, "end"]) & arm.loc[ok].notna()
    eligible = ok[admissible]
    valid = cohort.set_index("user_id").loc[eligible]
    info = pd.DataFrame(
        {
            "period": valid.academic_year,
            "cluster": valid.teacher_id,
            "start": valid.start,
            "gate_seconds": (
                passed.loc[eligible, "end"] - passed.loc[eligible, "start"]
            ).dt.total_seconds(),
            "arm": arm.loc[eligible].astype(int),
        }
    )
    info["log_gate"] = np.log1p(info.gate_seconds)
    info["closed"] = x.groupby("user_id").end.max()
    # Mark later contradictory pages for auditing only. Keep first-branch allocation.
    messages = x[x.problem_id.isin(MESSAGES)].copy()
    conflicts = messages.problem_id.map(MESSAGES).ne(messages.user_id.map(info.arm))
    info["mixed"] = info.index.isin(messages.loc[conflicts, "user_id"]).astype(int)
    post = x[x.problem_id.isin(POST) & x.user_id.isin(eligible)]
    if post.start.lt(post.user_id.map(branch.start)).any():
        raise ValueError("Outcome precedes observed branch")
    post = post.drop_duplicates(["user_id", "problem_id"])
    post = post.assign(full=post.continuous_score.eq(1).astype(int))
    scores = post.groupby("user_id").agg(
        seen=("problem_id", "size"), hits=("independent", "sum"), full=("full", "sum")
    )
    scores = scores.reindex(eligible, fill_value=0)
    info["success"] = scores.hits / len(POST)
    info["full_credit"] = scores.full / len(POST)
    info["complete"] = scores.seen.eq(len(POST)).astype(int)
    info["observed"] = scores.seen / len(POST)
    info["upper"] = info.success + 1 - info.observed
    info["conditional"] = info.success.where(info.complete == 1)
    flow = {
        "first_target": len(first),
        "regular_years": len(cohort),
        "no_gate": len(cohort) - len(gate),
        "failed_gate": len(gate) - len(passed),
        "gate_pass": len(passed),
        "missing_branch": len(passed) - len(ok),
        "ambiguous": len(ok) - len(eligible),
        "eligible": len(eligible),
        "conflicting_pages": int(info.mixed.sum()),
    }
    return info, flow


def prior_events(d, info):
    x = d.loc[d.user_id.isin(info.index) & d.psa_id.ne(TARGET)].copy()
    # Exclude in-progress assignments as a whole, not just the overlapping question.
    finish = x.groupby(["user_id", "assignment_id"]).end.transform("max")
    x = x.loc[
        finish.lt(x.user_id.map(info.start))
        & ~x.problem_id.isin([1505320, 1641490])
        & x.section_names.str.contains("Skill Builder|posttest", case=False)
    ]
    return x.sort_values(["end", "problem_log_id"])


def summarize(x):
    """Only within-assignment transitions whose predecessor ended before the next item."""
    rows = []
    for sid, g in x.groupby("user_id"):
        latest = g[g.assignment_id == g.assignment_id.iloc[-1]]
        older = g[g.assignment_id != g.assignment_id.iloc[-1]]
        row = {
            "user_id": sid,
            "n_prior": g.assignment_id.nunique(),
            "first_prior": g.end.min(),
            "last_prior": g.end.max(),
        }
        for name, items in [("last", latest), ("pool", g)]:
            row[name + "_acc"] = items.independent.mean()
            row[name + "_help"] = items.helped.mean()
            row[name + "_size"] = np.log1p(len(items))
        # Count verified transitions separately from opportunities. No made-up values for missing pairs.
        grouped = g.groupby("assignment_id")
        pair = grouped.end.shift().lt(g.start)
        prev_err = pair & grouped.independent.shift().eq(0)
        prev_ok = pair & grouped.independent.shift().eq(1)
        row.update(
            errors=int(prev_err.sum()),
            recovery=int((prev_err & g.independent.eq(1)).sum()),
            regression=int((prev_ok & g.independent.eq(0)).sum()),
            earlier_assignments=older.assignment_id.nunique(),
        )
        rows.append(row)
    return pd.DataFrame(rows).set_index("user_id")


CURRENT = ["log_gate"]
LAST = ["last_acc", "last_help", "last_size"]
POOLED = ["pool_acc", "pool_help", "pool_size"]
FEATURES = {
    "current": CURRENT,
    "last": CURRENT + LAST,
    "pool": CURRENT + POOLED,
    "compact": CURRENT + LAST + POOLED,
    "transitions": CURRENT
    + LAST
    + POOLED
    + ["errors", "recovery", "regression", "earlier_assignments"],
}


def predict(train, test, features):
    def matrix(data):
        return np.column_stack([np.ones(len(data)), data[features].to_numpy(float)])

    if train.empty:
        raise ValueError("No training examples")
    beta = np.linalg.lstsq(matrix(train), train.success.to_numpy(float), rcond=None)[0]
    scores = np.einsum("ij,j->i", matrix(test), beta)
    if not np.isfinite(scores).all():
        raise ArithmeticError("Nonfinite action score")
    return scores


def decide(train, observations):
    out = pd.DataFrame(index=observations.index)
    out["learned_fixed"] = int(train.groupby("arm").success.mean().idxmax())
    for name, features in FEATURES.items():
        scores = np.column_stack(
            [
                predict(train[train.arm.eq(i)], observations, features)
                for i in range(len(ACTIONS))
            ]
        )
        out[name] = scores.argmax(axis=1)
        out["forecast_" + name] = np.clip(predict(train, observations, features), 0, 1)
    return out


def forward(d, recent):
    folds = []
    log = []
    for i, year in enumerate(YEARS[1:], 1):
        test = d[d.period == year]
        train = d[d.period.isin(YEARS[:i]) & d.closed.lt(test.start.min())]
        if (
            not train.index.intersection(test.index).empty
            or train.closed.max() >= test.start.min()
        ):
            raise ValueError("Leakage across school years")
        observations = test[FEATURES["transitions"]]
        decisions = decide(train, observations)
        truncated = observations.copy()
        truncated[POOLED] = observations[LAST].to_numpy()
        transitions = ["errors", "recovery", "regression", "earlier_assignments"]
        truncated[transitions] = recent.loc[test.index, transitions]
        replayed = decide(train, truncated)
        for name in ("pool", "transitions"):
            decisions[name + "_truncated"] = replayed[name]
            if not decisions.loc[test.n_prior == 1, name].equals(
                replayed.loc[test.n_prior == 1, name]
            ):
                raise ValueError("Truncation changed a single-assignment decision")
        folds.append(test.join(decisions))
        log.append(
            dict(
                period=year,
                train=len(train),
                test=len(test),
                teachers=test.cluster.nunique(),
                train_end=str(train.closed.max().date()),
                test_start=str(test.start.min().date()),
                **{
                    "train_" + name: int(train.arm.eq(a).sum())
                    for a, name in enumerate(ACTIONS)
                },
            )
        )
    return pd.concat(folds), log


def forecast_deltas(d):
    records = []
    for endpoint in ("success", "conditional"):
        observed = d.loc[d[endpoint].notna()]
        errors = {
            f: (observed["forecast_" + f] - observed[endpoint]) ** 2 for f in FEATURES
        }
        for a, b in [
            ("last", "current"),
            ("pool", "current"),
            ("compact", "last"),
            ("transitions", "compact"),
            ("transitions", "last"),
        ]:
            records.append(
                dict(
                    endpoint=endpoint,
                    model=a,
                    baseline=b,
                    mse=errors[a].mean(),
                    baseline_mse=errors[b].mean(),
                    **estimate(errors[a] - errors[b], observed.cluster),
                )
            )
    return records


def run(path):
    d = read(path)
    info, flow = targets(d)
    earlier = prior_events(d, info)
    eligible = info.join(summarize(earlier), how="inner")
    eligible["age_days"] = (
        eligible.start - eligible.first_prior
    ).dt.total_seconds() / 86400
    eligible["recent_days"] = (
        eligible.start - eligible.last_prior
    ).dt.total_seconds() / 86400
    last = earlier.groupby("user_id").assignment_id.transform("last")
    recent = summarize(earlier[earlier.assignment_id == last])
    held, folds = forward(eligible, recent)
    flow.update(history=len(eligible), held=len(held), prior_rows=len(earlier))
    results = {"math_flow": [flow], "math_folds": folds}
    sets = {
        "all": info[info.period.isin(YEARS[1:])],
        "history": held,
        "multiple": held[held.n_prior > 1],
    }
    for name, part in sets.items():
        metrics = [
            "success",
            "complete",
            "observed",
            "upper",
            "full_credit",
            "conditional",
            "mixed",
            "log_gate",
        ]
        if name != "all":
            metrics += ["last_acc", "pool_acc", "n_prior"]
        results["math_" + name + "_arms"] = by_arm(part, ACTIONS, metrics)
        results["math_" + name + "_effects"] = arm_differences(
            part, ACTIONS, ["success", "complete", "observed", "full_credit"]
        )
        if name == "all":
            continue
        results["math_" + name + "_support"] = [
            {
                "n": len(part),
                "teachers": part.cluster.nunique(),
                "median_oldest_days": part.age_days.median(),
                "median_latest_days": part.recent_days.median(),
                "median_assignments": part.n_prior.median(),
            }
        ]
        comparisons = [
            ("last", "current"),
            ("pool", "current"),
            ("compact", "last"),
            ("transitions", "last"),
            ("transitions", "compact"),
            ("transitions", "pool"),
            ("transitions", "current"),
            ("transitions", "mix"),
        ]
        comparisons += [
            (f, control)
            for f in ("last", "pool", "transitions")
            for control in (*ACTIONS, "learned_fixed")
        ]
        comparisons += [
            ("pool", "last"),
            ("pool", "pool_mix"),
            ("pool", "pool_truncated"),
            ("transitions", "transitions_truncated"),
        ]
        policy_names = [
            *FEATURES,
            "learned_fixed",
            "pool_truncated",
            "transitions_truncated",
        ]
        policies, contrasts = compare(
            part, ACTIONS, policy_names, comparisons, "transitions"
        )
        results["math_" + name + "_policies"] = policies
        results["math_" + name + "_deltas"] = contrasts
        results["math_" + name + "_forecast"] = forecast_deltas(part)
        yearly = []
        for year, block in part.groupby("period"):
            _, audit = compare(block, ACTIONS, policy_names, comparisons, "transitions")
            yearly.extend(dict(period=year, **record) for record in audit)
        results["math_" + name + "_by_year"] = yearly
    return results
