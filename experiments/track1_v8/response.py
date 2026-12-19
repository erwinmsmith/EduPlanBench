from core import DEV, LATER, eligible, group, records, save


def delivery(labs):
    evidence = []
    first = []
    summ = []
    ret = []
    for l in labs:
        d = [x for x in records if x["lab"] == l]
        for (u,), v in group(d, ("id",)).items():
            by = group(v, ("i",))
            init = by[(0,)]
            nxt = by.get((1,), [])
            arm = init[0]["arm"]
            assert set(x["arm"] for x in v) == {arm}
            failed = [x for x in init if not x["pass_all"]]
            work = {x["fn"]: x for x in nxt}
            if failed:
                first.append(
                    dict(
                        lab=l,
                        id=u,
                        arm=arm,
                        initial_failures=len(failed),
                        delivered=int(any(x["feedback"] for x in failed)),
                        returns=int(bool(nxt)),
                        all_initial_repaired=int(
                            all(
                                x["fn"] in work and work[x["fn"]]["pass_all"]
                                for x in failed
                            )
                        ),
                        changed_to_pass=int(
                            all(
                                x["fn"] in work
                                and work[x["fn"]]["pass_all"]
                                and x["code"]
                                and work[x["fn"]]["code"]
                                and work[x["fn"]]["code"] != x["code"]
                                for x in failed
                            )
                        ),
                        missing=int(any(x["fn"] not in work for x in failed)),
                    )
                )
        for (u, fn), v in group(d, ("id", "fn")).items():
            for i, x in enumerate(v):
                if not x["feedback"]:
                    continue
                assert not x["pass_all"] and eligible(x)
                y = v[i + 1] if i + 1 < len(v) else None
                a = eligible(y) if y else False
                changed = bool(y and y["code"] and x["code"] != y["code"])
                same = bool(y and x["code"] == y["code"])
                repaired = bool(y and y["pass_all"])
                before = x["behavior"]
                after = y["behavior"] if y else ""
                healed = (
                    any(vec == ("0", "1") for vec in zip(before, after)) if a else False
                )
                regress = (
                    any(vec == ("1", "0") for vec in zip(before, after)) if a else False
                )
                both = healed and regress
                evidence.append(
                    dict(
                        lab=l,
                        id=u,
                        fn=fn,
                        i=x["i"],
                        arm=x["arm"],
                        feedback=x["feedback"],
                        follow=int(y is not None),
                        immediate=int(bool(y and y["i"] == x["i"] + 1)),
                        edit=int(changed),
                        same=int(same),
                        both_masks=int(a),
                        healed=int(healed),
                        regression=int(regress),
                        mixed=int(both),
                        passed=int(repaired),
                        edited_passed=int(changed and repaired),
                    )
                )
        for arm in sorted({x["arm"] for x in d}):
            for table, out, start in [(evidence, summ, 6), (first, ret, 3)]:
                g = [x for x in table if x["lab"] == l and x["arm"] == arm]
                if not g:
                    continue
                out.append(
                    dict(
                        lab=l,
                        arm=arm,
                        n=len(g),
                        students=len(set(x["id"] for x in g)),
                        **{k: sum(x[k] for x in g) for k in list(g[0])[start:]},
                    )
                )
    print(
        "flow",
        len(evidence),
        len(set(x["id"] for x in evidence)),
        {k: sum(x[k] for x in evidence) for k in list(evidence[0])[6:]},
    )
    save("feedback_events", evidence)
    save("feedback_summary", summ)
    save("first_lab", first)
    save("first_summary", ret)


if __name__ == "__main__":
    delivery(DEV + LATER)
