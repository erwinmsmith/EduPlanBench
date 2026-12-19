"""Build actionable conference plans, with an explicit correction step for wrong test hints.
This is a retrospective aid. The response engine only reveals a selected input.
"""

import ast
import csv
import gzip
import json
from collections import Counter

from core import jlog, records, save
from feedback import answer

read = lambda p: json.load(open(p + ".json"))
table = lambda p: list(csv.DictReader(open(p + ".csv", encoding="utf-8-sig")))
lessons = {
    "is_edge_sorted": "边长的顺序与相等",
    "classify_by_edges": "先确认可成三角形，再比较相等边",
    "classify_by_angles": "先判定三边能否成形，再比较平方和",
    "count_strings": "字符串计数的边界是否包含等号",
    "is_prime": "1、平方数与试除终点",
    "is_zigzag": "依次检查全部内部元素，注意严格比较",
    "get_names": "姓名组合的双层遍历次序",
    "average_scores": "每份作业分别扣分后再求均值",
    "count_words": "首次出现与再次出现时如何计数",
    "average_prices": "按商品分别累计金额和次数",
    "count_bigrams": "相邻词对的重叠和重复",
}


def main():
    checks = read("example_values")
    a = read("class_tests")
    assert len(a) == 11 and all(r["verified"] for v in a.values() for r in v)
    for r in checks.values():
        if "multi" in r:
            assert all(
                answer(r["problem"], ast.literal_eval(x)) == ast.literal_eval(y)
                for x, y in r["multi"]
            )
        else:
            assert (
                repr(answer(r["problem"], ast.literal_eval(r["arguments"])))
                == r["reference"]
            )
    d = {(r["id"], r["fn"], r["i"]): r for r in records}
    steps = [json.loads(l) for l in gzip.open("clocked_paths.jsonl.gz")]
    verified = [x for x in steps if x["policy"] == "Adaptive" and x["mode"] == "own"]
    ev = {(x["id"], x["fn"], x["i"]): x for x in verified}
    plans = []
    result = Counter()
    for p in table("feedback_events"):
        key = p["id"], p["fn"], int(p["i"])
        cur = d[key]
        assert p["feedback"] == cur["feedback"]
        v = checks.get(cur["feedback"])
        status = (
            v["result"] if v else "unparsed" if cur["arm"] == "tc" else "explanation"
        )
        route = {
            "mismatch": "先更正提示，演算原例再检查作业",
            "same": "请学生解释测试例的预期结果",
            "rounded": "核实显示精度，再解释算式",
            "unparsed": "要求澄清不完整的题面",
            "explanation": "将文字解释转换成可检验的例子",
        }[status]
        stage = dict(
            id=key[0],
            fn=key[1],
            i=key[2],
            focus=lessons[key[1]],
            feedback=cur["feedback"],
            review=status,
            first=route,
        )
        result[status] += 1
        if key in ev:
            x = ev[key]
            assert (
                x["before"] == cur["behavior"]
                and x["after"] == d[key[0], key[1], x["next"]]["behavior"]
            )
            st = []
            covered = set()
            for q in x["path"]:
                j = q["case"]
                outcome = x["before"][j] + x["after"][j]
                label = {
                    "01": "请说明这次修改为什么有效",
                    "00": "定位仍未解决的具体条件",
                    "10": "比较新旧两稿，复查此前通过的用例",
                    "11": "保留作独立复核",
                }[outcome]
                assert q["mark"] == outcome[-1]
                st.append(
                    dict(
                        example=j + 1,
                        observed=outcome,
                        activity=label,
                        new=bool(q["new"]),
                    )
                )
                if outcome != "11":
                    covered.add(outcome)
            assert len(covered) == sum(k["new"] for k in st)
            stage.update(steps=st, after=x["next"], first_complete=x["earliest"])
        else:
            stage["followup"] = "无下次可比记录，保留待核查状态"
        plans.append(stage)
    print("plans", len(plans), result)
    assert len(plans) == 417 and len(verified) == 389
    jlog("conferences", plans)
    rows = []
    for mode in ["current", "own"]:
        for policy in ["Instructor", "Fixed", "Adaptive"]:
            v = [x for x in steps if x["mode"] == mode and x["policy"] == policy]
            assert len(v) == 389
            for x in v:
                assert sorted(t["case"] for t in x["path"]) == list(range(10))
                c = {a + b for a, b in zip(x["before"], x["after"])} - {"11"}
                for n, t in enumerate(x["path"], 1):
                    j = t["case"]
                    c.discard(x["before"][j] + x["after"][j])
                    if not c:
                        break
                assert n == x["earliest"]
            rows.append(
                dict(
                    mode=mode,
                    policy=policy,
                    n=len(v),
                    students=len(set(x["id"] for x in v)),
                    examples=sum(x["earliest"] for x in v),
                    **{
                        "at_" + str(i): sum(x["earliest"] <= i for x in v)
                        for i in range(1, 11)
                    },
                )
            )
    save("clocked_summary", rows)
    for p in ["feedback_events", "checked_feedback"]:
        z = table(p)
        print(p, len(z), len(set(r["id"] for r in z)))
    for kind in ["All", "Peers", "Last"]:
        z = [json.loads(l) for l in gzip.open("future_sql.jsonl.gz")]
        z = [t for t in z if t["mode"] == kind and t["policy"] == "Conditional"]
        assert all(x["exact"] == x["in_bank"] for x in z)
        print(kind, len(z), sum(r["exact"] for r in z))


if __name__ == "__main__":
    main()
