"""Offline smoke tests with synthetic public states and instrumented decisions."""

import json, unittest
from pathlib import Path
from eduplan_v3.engine import C, public_problem, launch, run, apply, score
from eduplan_v3.policy import parse
from eduplan_v3.jobs import jobs, request_body
from eduplan_v3.world import Forecast


def dialogue():
    return dict(
        track=2,
        id="demo",
        group="test",
        goal="sequence",
        public={"question": "q", "student_work": "try"},
        catalog=[
            {"diagnosis": "a"},
            {"diagnosis": "b"},
            {"tutor": "c"},
            {"tutor": "d"},
            {"tutor": "e"},
        ],
        private={"order": [1, 3, 2, 4], "replies": ["first", "second", "third"]},
    )


class Mock:
    def __init__(self):
        self.calls = []

    def __call__(self, q, spec):
        self.calls.append(json.loads(json.dumps(q)))
        kind = spec["kind"]
        if kind == "act":
            obj = dict(intent="test", id=0)
        elif kind == "reflect":
            obj = dict(lesson="try another")
        elif kind == "judge":
            obj = dict(scores=list(range(spec["count"])))
        elif kind == "propose":
            obj = dict(plan=spec["allowed"][: spec["size"]])
        else:
            obj = dict(plan=list(range(spec.get("size", spec["n"]))))
        result = parse(obj, spec)
        assert result is not None
        return result, dict(hashes=[], tokens=0, malformed=False)


class Tests(unittest.TestCase):
    def trial(self, name, h=10):
        mock = Mock()
        return run(dialogue(), h, name, mock, 42), mock.calls

    def test_open_repair(self):
        a, q = self.trial("Open")
        b, r = self.trial("Repair")
        self.assertEqual(q, r)
        self.assertEqual(len(r), 1)
        self.assertEqual([z["choice"] for z in a["trace"][:6]], [0, 1, 2, 3, 4, 0])
        self.assertEqual([z["choice"] for z in b["trace"]], [0, 1, 2, 3, 2, 4])

    def test_blind(self):
        a, q = self.trial("Blind")
        b, r = self.trial("PlanExec")
        self.assertEqual([z["step"] for z in a["requests"]], [0, 4, 8])
        self.assertEqual(len(q), len(r))
        for x, y in zip(q, r):
            self.assertEqual(x["instruction"], y["instruction"])
            self.assertEqual(set(x["state"]), {"attempts", "window", "step", "blocked"})
            self.assertIn("recent", y["state"])

    def test_event(self):
        a, q = self.trial("Event")
        self.assertEqual(a["requests"][1]["step"], 1)

    def test_reflexion(self):
        a, q = self.trial("Reflexion", 3)
        b, r = self.trial("ReAct", 3)
        self.assertEqual(q[0], r[0])
        self.assertEqual(len(q), 5)
        self.assertEqual(q[2]["state"]["memory"], ["try another"])
        self.assertEqual(r[1]["state"]["recent"][0][1], "test")

    def test_search(self):
        for key in ("ToT", "LATS"):
            a, q = self.trial(key)
            self.assertTrue(any(r["trigger"] == "judge" for r in a["requests"]))
            self.assertGreater(a["expanded"], 1)
            self.assertTrue(a["decisions"][0]["tree"])
            self.assertNotIn("private", json.dumps(q))
            if key == "LATS":
                top = next(
                    x for x in a["decisions"][0]["tree"] if x.get("parent") == ()
                )
                self.assertEqual(sum(top["visits"]), C["tree_visits"])

    def test_offline(self):
        for a in C["controls"]:
            self.assertFalse(self.trial(a)[1])

    def test_format_correction(self):
        spec = dict(kind="propose", n=9, allowed=[2, 5], size=2)
        body = request_body("task", spec, 1)
        system = body["messages"][0]["content"]
        self.assertIn('"plan"', system)
        self.assertIn("2, 5", system)
        self.assertNotIn('"allowed"', system)
        self.assertNotIn('"kind"', system)
        self.assertIn(
            '"lesson"',
            request_body("task", dict(kind="reflect"), 1)["messages"][0]["content"],
        )

    def test_validator(self):
        self.assertIsNone(parse({"plan": [0, 0]}, dict(kind="order", n=2)))
        self.assertIsNone(parse({"id": True, "intent": "x"}, dict(kind="act", n=2)))
        self.assertIsNone(parse({"scores": [11]}, dict(kind="judge", count=1)))
        self.assertIsNone(
            parse({"plan": [2]}, dict(kind="propose", n=3, size=1, allowed=[1]))
        )

    def test_no_text_reward(self):
        r, _ = self.trial("Fixed")
        for s in r["trace"]:
            s["claim"] = "success"
        self.assertEqual(r["summary"], score(dialogue(), 10, r["trace"]))

    def test_public_only(self):
        x = dialogue()
        s = launch(x, 8)
        p = public_problem(x)
        self.assertNotIn("private", p)
        apply(x, s, 1)
        w = Forecast(p, s, list(range(5)), {2})
        self.assertNotIn(2, [a[0] for a in w.options(())])
        self.assertIn(2, [a[0] for a in w.options((3,))])

    @unittest.skipUnless(
        Path("bank/T3.jsonl").exists(), "rebuild banks to check the full manifest"
    )
    def test_grid(self):
        for mode, n in [("live", 37800), ("rules", 16800)]:
            keys = [(t["id"], h, a) for t, h, a, s in jobs([1, 2, 3], mode)]
            self.assertEqual(len(keys), n)
            self.assertEqual(len(set(keys)), n)

    @unittest.skipUnless(Path("bank/T3.jsonl").exists(), "rebuild the task banks first")
    def test_real_edges(self):
        for t, h, a, seed in jobs([1, 2, 3], "live", 2):
            z = run(t, h, a, Mock(), seed)
            self.assertLessEqual(len(z["trace"]), h)
            self.assertTrue(0 <= z["summary"]["Overall"] <= 1)
