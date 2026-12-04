import datetime
import json
import os
import time
import unittest

from etzmind.energy import Budget, Meter
from etzmind.night import Night
from etzmind.twin import run_twin

from ._util import BACKENDS, HomeCase, meter


class TestEnergy(unittest.TestCase):
    def test_report_sums_and_sources(self):
        m = meter()
        with m.span("a") as a:
            m.remote("llm", 2.0, tokens_in=10, tokens_out=5)          # 200 J measured
            with m.span("b") as b:
                r = m.remote("unknown-box", 1.0)                      # 250 J estimated (no config)
                sum(i * i for i in range(20000))
        self.assertEqual(r["source"], "estimated")
        self.assertAlmostEqual(b.measured_j, 0.0)
        self.assertGreaterEqual(b.estimated_j, 250.0)
        self.assertAlmostEqual(a.measured_j, 200.0)
        self.assertGreaterEqual(a.estimated_j, 250.0)                  # inclusive of b
        self.assertEqual(a.source, "mixed")
        rep = m.report()
        self.assertAlmostEqual(rep["joules"], rep["measured_j"] + rep["estimated_j"])
        self.assertAlmostEqual(sum(v["joules"] for v in rep["by_label"].values()), rep["joules"])
        self.assertAlmostEqual(rep["joules"], a.joules)                # exclusive labels add up to the outer span
        self.assertAlmostEqual(rep["measured_j"], 200.0)
        self.assertTrue(any(s.startswith("remote:llm:measured") for s in rep["by_label"]["a"]["sources"]))
        self.assertTrue(any("no backend config" in s for s in rep["by_label"]["b"]["sources"]))
        self.assertTrue(any(s.startswith("cpu:estimated") for s in rep["by_label"]["b"]["sources"]))
        self.assertEqual(rep["source"], "mixed")
        self.assertAlmostEqual(rep["wall_s"], a.wall_s)

    def test_no_sensors_is_estimated(self):
        m = Meter(local_watts={"gpu": False})
        with m.span("work"):
            sum(i * i for i in range(300000))
        rep = m.report()
        self.assertEqual(rep["measured_j"], 0.0)
        self.assertGreater(rep["estimated_j"], 0.0)
        self.assertEqual(rep["source"], "estimated")
        self.assertIsNone(m.gpu_watts())

    def test_remote_outside_span(self):
        m = Meter(local_watts={"gpu": False}, backends=BACKENDS)
        m.remote("llm", 3.0)
        rep = m.report()
        self.assertAlmostEqual(rep["by_label"]["remote:llm"]["measured_j"], 300.0)
        self.assertAlmostEqual(rep["joules"], 300.0)

    def test_gpu_watts_cost_and_cache(self):
        m = Meter()
        t0 = time.perf_counter()
        vals = [m.gpu_watts() for _ in range(40)]
        avg = (time.perf_counter() - t0) / 40
        self.assertLess(avg, 0.05)
        self.assertLessEqual(m.gpu_calls, 1)
        self.assertTrue(all(v is None for v in vals) or all(isinstance(v, float) for v in vals))
        m2 = Meter()
        m2._gpu_exe = os.path.join("no", "such", "nvidia-smi-binary")
        self.assertIsNone(m2.gpu_watts())
        self.assertTrue(m2._gpu_absent)                                   # cached "not present"
        self.assertIsNone(m2.gpu_watts())
        self.assertEqual(m2.gpu_calls, 0)

    def test_budget(self):
        b = Budget(100.0)
        self.assertEqual(b.charge(60.0), 0.0)
        self.assertAlmostEqual(b.left(), 40.0)
        self.assertAlmostEqual(b.charge(50.0), 10.0)                     # never refuses, reports the overdraft
        self.assertAlmostEqual(b.left(), -10.0)
        self.assertEqual(Budget(None).charge(1e9), 0.0)


class Kill(BaseException):
    pass


class TestTwin(HomeCase):
    def test_resume_after_interruption(self):
        qs = [{"id": "q%d" % i, "q": "x%d" % i, "gold": str(i)} for i in range(6)]
        calls = {"old": [], "new": [], "ruler": []}
        state = {"kill_at": "q3"}

        def old_fn(q):
            calls["old"].append(q["id"])
            return {"answer": q["gold"] if int(q["id"][1]) % 2 else "wrong", "seconds": 0.5, "joules": 10.0}

        def new_fn(q):
            calls["new"].append(q["id"])
            if q["id"] == state["kill_at"]:
                state["kill_at"] = None
                raise Kill()
            return {"answer": q["gold"], "seconds": 1.0, "joules": None}

        def ruler_fn(q):
            calls["ruler"].append(q["id"])
            return {"answer": "wrong", "seconds": 0.1, "joules": 1.0}

        grade = lambda q, a: 1.0 if a == q["gold"] else 0.0
        out = os.path.join(self.home, "twin.jsonl")
        with self.assertRaises(Kill):
            run_twin(qs, old_fn, new_fn, grade, out, ruler_fn=ruler_fn)
        rows = [json.loads(x) for x in self.lines("twin.jsonl")]
        self.assertEqual([(r["id"], r["arm"]) for r in rows],
                         [("q0", "old"), ("q0", "new"), ("q0", "ruler"), ("q1", "new"), ("q1", "old"),
                          ("q1", "ruler"), ("q2", "old"), ("q2", "new"), ("q2", "ruler")])
        res = run_twin(qs, old_fn, new_fn, grade, out, ruler_fn=ruler_fn)
        self.assertEqual(calls["old"], ["q%d" % i for i in range(6)])     # nothing finished ran twice
        self.assertEqual(calls["new"], ["q0", "q1", "q2", "q3", "q3", "q4", "q5"])
        self.assertEqual(len(calls["ruler"]), 6)
        rows = [json.loads(x) for x in self.lines("twin.jsonl")]
        self.assertEqual(len(rows), 18)
        self.assertEqual(len(set((r["id"], r["arm"]) for r in rows)), 18)
        self.assertEqual(res["n"], 6)
        self.assertAlmostEqual(res["old"], 0.5)
        self.assertAlmostEqual(res["new"], 1.0)
        self.assertEqual(res["only_new"], 3)
        self.assertAlmostEqual(res["seconds"]["new"], 1.0)
        self.assertAlmostEqual(res["joules"]["old"], 10.0)
        self.assertIsNone(res["joules"]["new"])
        self.assertEqual(res["ruler"]["tag"], "[vanilla]")
        self.assertEqual(res["ruler"]["mean"], 0.0)
        self.assertEqual(res["ran_now"], {"old": 3, "new": 3, "ruler": 3})
        # alternating order on the second half too
        q3 = [r["arm"] for r in rows if r["id"] == "q3"]
        q4 = [r["arm"] for r in rows if r["id"] == "q4"]
        self.assertEqual(q3, ["new", "old", "ruler"])
        self.assertEqual(q4, ["old", "new", "ruler"])

    def test_errored_arm_is_retried(self):
        qs = [{"id": "a", "q": "x", "gold": "1"}]
        flaky = {"n": 0}

        def new_fn(q):
            flaky["n"] += 1
            if flaky["n"] == 1:
                raise RuntimeError("backend down")
            return {"answer": "1"}

        out = os.path.join(self.home, "t2.jsonl")
        r1 = run_twin(qs, lambda q: {"answer": "1"}, new_fn, lambda q, a: float(a == "1"), out)
        self.assertEqual(r1["errors"]["new"], 1)
        r2 = run_twin(qs, lambda q: {"answer": "1"}, new_fn, lambda q, a: float(a == "1"), out)
        self.assertEqual(r2["errors"]["new"], 0)
        self.assertEqual(r2["new"], 1.0)


class TestNight(HomeCase):
    def test_night_rolls_back_trust_on_worse_exam(self):
        t = self.tree()
        t.stage("binah")(lambda ctx: (_ for _ in ()).throw(ValueError("hard")) if "hard" in ctx["question"]
                         else None)
        t.stage("hod")(lambda ctx: ctx.__setitem__("confidence", 0.9))
        t.stage("malchut")(lambda ctx: (ctx.arm("m"), ctx.__setitem__("answer", "x")))
        hard = t.run("a hard one")
        good = t.run("an easy one")
        t.feedback(good["run"], 1.0, "exam")
        t.feedback(hard["run"], 0.0, "exam")
        n = Night(t)
        self.assertEqual(n.gather(), 2)
        self.assertEqual(n.gather(), 0)                                   # not logged twice
        ms = n.moments()
        self.assertEqual([m["ckpt_id"].split("-")[0] for m in ms], ["good", "hard"])   # azamra: good first
        before = t.trust.mean("m", "general")
        replayed = []

        def replay(payload):
            replayed.append(payload["kind"])
            t.trust.update("m", "general", 0.0)

        score = {"v": 1.0}

        def exam():
            s = score["v"]
            score["v"] = 0.5                                              # the night made it worse
            return s

        rec = n.run_night(replay, exam, passes=1)
        self.assertEqual(replayed, ["good", "hard"])
        self.assertTrue(rec["rolled_back"])
        self.assertAlmostEqual(t.trust.mean("m", "general"), before)
        self.assertIsNone(n.maybe_night(replay, exam, now=datetime.datetime(2026, 11, 15, 12, 0)))


if __name__ == "__main__":
    unittest.main()
