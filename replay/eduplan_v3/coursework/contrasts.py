"""Author-created diagnostic exercises for the 37 original MOOCCubeX items.

All SQL statements are local constants. A foil represents a possibility for
discussion, never a learner answer. Only the exercise data can be interchanged.
"""

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from functools import cache

from .skills import REF


@dataclass(frozen=True)
class Prompt:
    topic: str
    schema: str
    rows: tuple
    correct: str
    contrast: str
    expected: tuple
    feedback: str


BANK = {}


def add(ids, topic, rows, correct, contrast, expected, note, schema="number"):
    for key in ids:
        q = 5824000 + key
        if q in BANK:
            raise ValueError("Repeated prompt")
        BANK[q] = Prompt(
            topic, schema, tuple(rows), correct, contrast, tuple(expected), note
        )


def select(ids, topic, rows, c, w, expected, note, schema="number"):
    query = "SELECT rowid FROM T WHERE {} ORDER BY rowid"
    add(ids, topic, rows, query.format(c), query.format(w), expected, note, schema)


select(
    [716, 723, 763],
    "标出分支为真时能入选的记录",
    [(0, 1, 1), (1, 0, 1), (1, 1, 0), (0, 0, 0)],
    "(a AND b) OR c",
    "a AND (b OR c)",
    [1, 2, 3],
    "先计算 AND。对照 a 为假但 c 为真的行，交换括号会改变结果。",
    "flags",
)
select(
    [726],
    "比较两列文本编号",
    [("120", "15"), ("35", "4"), ("88", "63")],
    "a>b",
    "CAST(a AS INTEGER)>CAST(b AS INTEGER)",
    [3],
    "文本逐字符比较，转为整数后比较的是数值。",
    "pair",
)
select(
    [729, 788],
    "保留包括两端在内的数值区间",
    [19, 20, 26, 30, 31],
    "x BETWEEN 20 AND 30",
    "x IN (20,30)",
    [2, 3, 4],
    "测试区间内部的值。枚举两端不能表示整个区间。",
)
select(
    [741, 761],
    "保留整个下半年，含最后一天的下午",
    ["2024-06-30 23:59", "2024-07-01", "2024-12-31 16:30", "2025-01-01"],
    "x>='2024-07-01' AND x<'2025-01-01'",
    "x BETWEEN '2024-07-01' AND '2024-12-31'",
    [2, 3],
    "这里统一使用 ISO 时间文本。以下一个周期的起点作开边界可保留最后一天的时间。",
    "date",
)
select(
    [744, 796],
    "找出以林开头的文字",
    ["林", "林涛", "王林", "小林子"],
    "x LIKE '林%'",
    "x LIKE '%林%'",
    [1, 2],
    "前缀要求从第一个字符开始。比较林涛与王林。",
    "text",
)
select(
    [746, 785],
    "选取两个专业的并集",
    ["物理", "化学", "数学"],
    "x IN ('物理','化学')",
    "x='物理' AND x='化学'",
    [1, 2],
    "一条记录只需符合两个备选值之一。",
    "text",
)
select(
    [747],
    "按左闭右开区间筛选成绩",
    [69, 70, 75, 80, 81],
    "x>=70 AND x<80",
    "x BETWEEN 70 AND 80",
    [2, 3],
    "比较 70 和 80。BETWEEN 包含右端点。",
)
select(
    [750, 786],
    "找出任意位置出现目标词的记录",
    ["游泳", "喜欢游泳", "游泳队", "跑步"],
    "instr(x,'游泳')>0",
    "x LIKE '游泳%'",
    [1, 2, 3],
    "把游泳放在词首和中间，检查两条记录能否同时命中。",
    "text",
)
add(
    [755],
    "对照按录入顺序取首项和取最大值",
    [60, 90, 70],
    "SELECT x FROM T ORDER BY rowid LIMIT 1",
    "SELECT MAX(x) FROM T",
    [60],
    "明确录入顺序以后，第一项不一定是最大的数。",
)
add(
    [756, 767],
    "把明细按班级汇总，检查每班人数",
    [1, 1, 2],
    "SELECT x,COUNT(*) FROM T GROUP BY x ORDER BY x",
    "SELECT x,1 FROM T ORDER BY rowid",
    [(1, 2), (2, 1)],
    "在 SQLite 中实际比较明细和分组结果。这项练习不能裁定 Access 对查询类型的命名。",
)
select(
    [758],
    "选出至少满足一项的记录",
    [(1, 1, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)],
    "a OR b",
    "a AND b",
    [1, 2, 3],
    "仅满足一项的记录可以区分交集与并集。",
    "flags",
)
select(
    [759, 760],
    "同时排除两类职务",
    ["经理", "主管", "工程师"],
    "x NOT IN ('经理','主管')",
    "x<>'经理' OR x<>'主管'",
    [3],
    "逐项排除时使用 AND，也可以写 NOT IN。",
    "text",
)
add(
    [778],
    "只输出成绩并把列名改为 grade",
    [62, 88],
    "SELECT x AS grade FROM T ORDER BY rowid",
    "SELECT x FROM T ORDER BY rowid",
    [62, 88],
    "比较输出列名。别名不会改变原始成绩。",
)
add(
    [779, 792, 817],
    "按成绩从低到高输出",
    [77, 95, 72],
    "SELECT x FROM T ORDER BY x ASC",
    "SELECT x FROM T ORDER BY x DESC",
    [72, 77, 95],
    "ASC 表示升序，DESC 表示降序。排序依据必须明确。",
)
add(
    [782, 830],
    "筛选至少有三条记录的小组",
    [1, 1, 2, 2, 2, 3, 3, 3, 3],
    "SELECT x FROM T GROUP BY x HAVING COUNT(*)>=3 ORDER BY x",
    "SELECT x FROM T GROUP BY x HAVING COUNT(*)>3 ORDER BY x",
    [2, 3],
    "先分组，再用 HAVING 检查组大小。不要漏掉恰好三条的组。",
)
select(
    [783, 789],
    "分别识别缺失值、空文本与零",
    [None, "", 0, 80],
    "x IS NULL",
    "x=''",
    [1],
    "空文本和零都已录入，缺失要用 IS NULL。",
    "nullable",
)
add(
    [791],
    "只投影成绩列",
    [88, 97],
    "SELECT x FROM T ORDER BY rowid",
    "SELECT rowid,x FROM T ORDER BY rowid",
    [88, 97],
    "SELECT 的列清单控制输出字段数量。",
)
select(
    [800],
    "按条件选取合格记录",
    [45, 60, 77],
    "x>=60",
    "x<60",
    [2, 3],
    "WHERE 在输出前筛选符合条件的行。",
)
select(
    [802],
    "在开头匹配一个候选字符",
    ["甲组", "乙组", "甲乙组", "丙组"],
    "x GLOB '[甲乙]组'",
    "x GLOB '*组'",
    [1, 2],
    "SQLite 的 GLOB 方括号只匹配列出字符中的一个。",
    "text",
)
add(
    [807],
    "按编号从高到低排列",
    [3, 1, 5],
    "SELECT x FROM T ORDER BY x DESC",
    "SELECT x FROM T ORDER BY x ASC",
    [5, 3, 1],
    "检查第一行是否为最大编号。",
)
add(
    [808],
    "求记录数和平均分，保留重复成绩",
    [60, 60, 90],
    "SELECT COUNT(*),AVG(x) FROM T",
    "SELECT COUNT(DISTINCT x),AVG(DISTINCT x) FROM T",
    [(3, 70.0)],
    "两名学生同分也要分别计入。",
)
add(
    [818],
    "先按组统计，再按组号排序",
    [2, 1, 2],
    "SELECT x,COUNT(*) FROM T GROUP BY x ORDER BY x",
    "SELECT x,1 FROM T ORDER BY x",
    [(1, 1), (2, 2)],
    "ORDER BY 改变顺序，GROUP BY 改变每行代表的单位。",
)
select(
    [821],
    "保留食品中名称不包含面包的商品",
    [("食品", "蛋糕"), ("食品", "全麦面包"), ("文具", "笔")],
    "a='食品' AND b NOT LIKE '%面包%'",
    "a='食品' AND b<>'%面包%'",
    [1],
    "普通不等号会按字面比较。模式排除需要 NOT LIKE。",
    "pair",
)
add(
    [828],
    "按学号连接两次选课和学生名单",
    [(1, "甲"), (2, "乙")],
    "SELECT a.b,b.subject FROM T a JOIN E b ON a.a=b.sid ORDER BY b.rowid",
    "SELECT a.b,b.subject FROM T a CROSS JOIN E b ORDER BY b.rowid,a.a",
    [("甲", "数学"), ("甲", "物理")],
    "检查另一个没有选课的人是否被错误配对。",
    "roster",
)

COLUMNS = {"pair": "a,b", "roster": "a,b", "flags": "a,b,c"}


def result(db, sql, headers):
    cursor = db.execute(sql)
    return (
        tuple(d[0] for d in cursor.description) if headers else (),
        tuple(cursor.fetchall()),
    )


@cache
def show(q, example):
    """Use an example as input to a lesson. Never execute user-provided SQL."""
    prompt, data = BANK[q], BANK[example]
    if prompt.schema != data.schema or REF[q] != REF[example]:
        return None
    with closing(sqlite3.connect(":memory:")) as db:
        columns = COLUMNS.get(prompt.schema, "x")
        db.execute(f"CREATE TABLE T({columns})")
        for row in data.rows:
            values = row if isinstance(row, tuple) else (row,)
            db.execute(f"INSERT INTO T VALUES({','.join('?' for _ in values)})", values)
        if prompt.schema == "roster":
            db.executescript(
                "CREATE TABLE E(sid,subject);INSERT INTO E VALUES(1,'数学'),(1,'物理');"
            )
        headers = q == 5824778
        a, b = (result(db, stmt, headers) for stmt in (prompt.correct, prompt.contrast))
    return {
        "distinguishes": a != b,
        "answer": a,
        "alternative": b,
        "feedback": prompt.feedback,
    }


def validate():
    if set(BANK) != set(REF):
        raise ValueError("Course coverage changed")
    for q, prompt in BANK.items():
        evidence = show(q, q)
        expected = tuple(
            row if isinstance(row, tuple) else (row,) for row in prompt.expected
        )
        if not evidence["distinguishes"] or evidence["answer"][1] != expected:
            raise ValueError(f"Unverified exercise {q}")
        if q == 5824778 and evidence["answer"][0] != ("grade",):
            raise ValueError("Incorrect alias")
