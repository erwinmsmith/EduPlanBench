"""The audit runs only these fixed local SQLite SELECTs, never text submitted by a model."""

import itertools
import sqlite3
from contextlib import closing

from .skills import TAGS

ARCHIVE = {
    "logic": (525, 585),
    "pattern": (386, 418),
    "nulls": (572, 612),
    "join": (190, 302),
    "project": (394, 456),
    "aggregate": (83, 196),
    "having": (340, 515),
    "sort": (612, 705),
}
# Each intermediate relation has a compact local fixture. No other table is accessible.
TASKS = {
    "pattern": (
        "Roster(sid INT, name TEXT)",
        "SELECT sid FROM Roster WHERE name LIKE '林%'",
        [
            "SELECT sid FROM Roster WHERE name LIKE '%林%'",
            "SELECT sid FROM Roster WHERE name='林'",
        ],
        "找出姓林的学生学号，名字中间包含林的不算",
        [(1, "林可"), (2, "王林"), (3, "宋清")],
    ),
    "logic": (
        "Attempts(sid INT, score INT)",
        "SELECT sid,score FROM Attempts WHERE score>=60 AND score<90",
        [
            "SELECT sid,score FROM Attempts WHERE score>=60 OR score<90",
            "SELECT sid,score FROM Attempts WHERE score>60 AND score<=90",
        ],
        "筛选成绩在左闭右开区间 [60,90) 的考试记录",
        [(1, 59), (2, 60), (3, 80), (4, 90)],
    ),
    "nulls": (
        "Attempts(sid INT, score INT)",
        "SELECT sid,score FROM Attempts WHERE score IS NOT NULL",
        [
            "SELECT sid,score FROM Attempts WHERE score<>NULL",
            "SELECT sid,score FROM Attempts WHERE score<>0",
        ],
        "分离未录入成绩，保留已有成绩，包括零分",
        [(1, None), (2, 0), (3, 90)],
    ),
    "join": (
        "A(sid INT, name TEXT)|B(sid INT, score INT)",
        "SELECT A.name,B.score FROM A JOIN B ON A.sid=B.sid",
        [
            "SELECT A.name,B.score FROM A,B",
            "SELECT DISTINCT A.name,B.score FROM A JOIN B ON A.sid=B.sid",
        ],
        "按学号匹配学生与考试记录，同一人同分的两次考试都应保留",
        [(1, "林可"), (2, "张宁"), (1, 70), (1, 70)],
    ),
    "project": (
        "Scores(sid INT, name TEXT, score INT)",
        "SELECT name AS student,score AS grade FROM Scores",
        ["SELECT * FROM Scores", "SELECT name,score FROM Scores"],
        "只保留姓名与成绩两列，依次命名为 student 和 grade",
        [(1, "林可", 72), (2, "张宁", 87)],
    ),
    "aggregate": (
        "Results(sid INT, score INT)",
        "SELECT sid,COUNT(*) AS n,AVG(score) AS m FROM Results GROUP BY sid",
        [
            "SELECT sid,COUNT(*) AS n,AVG(score) AS m FROM Results",
            "SELECT sid,COUNT(DISTINCT score) AS n,AVG(score) AS m FROM Results GROUP BY sid",
        ],
        "按学号报告考试次数和平均成绩，重复分数要分别计数",
        [(1, 60), (1, 60), (1, 90), (2, 75)],
    ),
    "having": (
        "Results(sid INT, score INT)",
        "SELECT sid,COUNT(*) AS n FROM Results GROUP BY sid HAVING COUNT(*)>=2",
        [
            "SELECT sid,COUNT(*) AS n FROM Results GROUP BY sid",
            "SELECT sid,COUNT(*) AS n FROM Results GROUP BY sid HAVING COUNT(*)>2",
        ],
        "每组统计考试次数，只保留至少考过两次的学生",
        [(1, 61), (1, 82), (2, 73)],
    ),
    "sort": (
        "Summary(sid INT, mean_score INT)",
        "SELECT sid,mean_score FROM Summary ORDER BY mean_score DESC,sid ASC",
        [
            "SELECT sid,mean_score FROM Summary ORDER BY mean_score ASC,sid ASC",
            "SELECT sid,mean_score FROM Summary ORDER BY mean_score DESC,sid DESC",
        ],
        "按均分降序排列，分数相同按学号升序",
        [(1, 70), (2, 85), (3, 85)],
    ),
}
assert set(TASKS) == set(TAGS)


def run(u, rows):
    schema, target, wrong, _, _ = TASKS[u]
    if not rows:
        return None
    with closing(sqlite3.connect(":memory:")) as db:
        for ddl in schema.split("|"):
            db.execute("CREATE TABLE " + ddl)
        for row in rows:
            if (
                not isinstance(row, (tuple, list))
                or len(row) != (3 if u == "project" else 2)
                or type(row[0]) != int
            ):
                return None
            dst = schema.split("(")[0]
            if u == "join":
                dst = "A" if type(row[1]) == str else "B"
            if (u == "pattern" or dst == "A") and type(row[1]) != str:
                return None
            if u == "project" and type(row[1]) != str:
                return None
            if (
                dst != "A"
                and u != "pattern"
                and type(row[-1]) != int
                and not (u == "nulls" and row[-1] is None)
            ):
                return None
            db.execute(
                "INSERT INTO " + dst + " VALUES(" + ",".join(["?"] * len(row)) + ")",
                row,
            )

        def result(stmt):
            z = db.execute(stmt)
            values = z.fetchall()
            return (
                [x[0] for x in z.description] if u == "project" else [],
                values if u == "sort" else sorted(values, key=repr),
            )

        sol = result(target)
        return {
            "canonical": sol,
            "alternatives": [result(q) for q in wrong],
            "distinguished": [result(q) != sol for q in wrong],
        }


def useful(u, rows):
    v = run(u, rows)
    return bool(v and all(v["distinguished"]))


def pedagogical(u, rr):
    # A stand-alone revision example must include a positive result,
    # and show both ends of an interval / a genuinely missing value where relevant.
    if not run(u, rr)["canonical"][1]:
        return False
    if u == "logic":
        return {60, 90} <= {r[1] for r in rr}
    if u == "nulls":
        return any(r[1] is None for r in rr)
    return True


def minimal(u):
    rows = TASKS[u][-1]
    for k in range(1, len(rows) + 1):
        for rr in itertools.combinations(rows, k):
            if pedagogical(u, rr) and useful(u, rr):
                return rr
    raise AssertionError(u)


# The goal consumes both independent diagnostics of the same Attempts relation.
# Intermediates are named so that the public dependency graph can be reconstructed.
STAGES = {
    "pattern": "SELECT sid,name FROM Roster WHERE name LIKE '林%'",
    "logic": "SELECT rowid AS event FROM Attempts WHERE score>=60 AND score<90",
    "nulls": "SELECT rowid AS event,sid,score FROM Attempts WHERE score IS NOT NULL",
    "join": "SELECT p.sid,p.name,v.score FROM pattern p JOIN nulls v ON p.sid=v.sid JOIN logic r ON r.event=v.event",
    "project": 'SELECT sid,name AS student,score AS grade FROM "join"',
    "aggregate": "SELECT sid,student,COUNT(*) AS n,AVG(grade) AS mean_score FROM project GROUP BY sid,student",
    "having": "SELECT a.* FROM aggregate a JOIN (SELECT sid FROM project GROUP BY sid HAVING COUNT(*)>=2) keep ON a.sid=keep.sid",
    "sort": 'SELECT * FROM "having" ORDER BY mean_score DESC,sid ASC',
}


def goal():
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(
            "CREATE TABLE Roster(sid INT,name TEXT); CREATE TABLE Attempts(sid INT,score INT); INSERT INTO Roster VALUES(1,'林可'),(2,'林安'),(3,'王林'),(4,'林真'); INSERT INTO Attempts VALUES(1,60),(1,80),(1,NULL),(2,80),(2,80),(2,90),(3,75),(3,77),(4,87);"
        )
        for u, z in STAGES.items():
            db.execute('CREATE TABLE "' + u + '" AS ' + z)
        out = db.execute(STAGES["sort"]).fetchall()
        if out != [(2, "林安", 2, 80.0), (1, "林可", 2, 70.0)]:
            raise ValueError("Unexpected project output")
        missing = db.execute(
            "SELECT rowid,sid FROM Attempts EXCEPT SELECT event,sid FROM nulls"
        ).fetchall()
        if missing != [(3, 1)]:
            raise ValueError("Unexpected missing-score list")
        return out, missing


if __name__ == "__main__":
    print(goal())
    for u in TAGS:
        print(u, minimal(u), run(u, minimal(u)))
