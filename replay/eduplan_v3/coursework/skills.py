"""Read from the content of the public course. Integer suffixes are appended to 5824xxx."""

# A direct lookup specifies the reference skill, never an agent-selected response.
TAGS = {
    "pattern": [744, 750, 786, 796, 802],
    "logic": [
        716,
        723,
        726,
        729,
        741,
        746,
        747,
        758,
        759,
        760,
        761,
        763,
        785,
        788,
        800,
        821,
    ],
    "nulls": [783, 789],
    "join": [828],
    "project": [778, 791],
    "aggregate": [755, 756, 767, 808, 818],
    "having": [782, 830],
    "sort": [779, 792, 807, 817],
}
TITLES = {
    "pattern": "按指定前缀筛选姓名",
    "logic": "用逻辑条件组合范围",
    "nulls": "在计算前识别空值",
    "join": "按学号连接名单与选课记录",
    "project": "选择输出列并命名",
    "aggregate": "按学生分组汇总",
    "having": "按组内记录数筛选",
    "sort": "按成绩降序排列",
}
VIDEOS = {
    "pattern": "6193844",
    "logic": "6193797",
    "nulls": "6193844",
    "join": "6193845",
    "project": "6193843",
    "aggregate": "6193847",
    "having": "6193847",
    "sort": "6193844",
}
NEED = {
    "pattern": [],
    "logic": [],
    "nulls": [],
    "join": ["pattern", "logic", "nulls"],
    "project": ["join"],
    "aggregate": ["project"],
    "having": ["aggregate"],
    "sort": ["having"],
}
REF = {5824000 + q: u for u, g in TAGS.items() for q in g}
