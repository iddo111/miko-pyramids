import json
import os
import threading
import unittest

from etzmind import keep as keepmod
from etzmind.tree import SEFIROT, Tree

from ._util import HomeCase, meter


def full_tree(t, seen, tiferet_saw=None, answer="42"):
    """All ten stages; chesed proposes three candidates, gevurah rejects 'bad'."""
    for s in SEFIROT:
        def mk(s=s):
            def fn(ctx):
                seen.append(s)
                if s == "keter":
                    ctx.arm("keter-reader")
                if s == "chesed":
                    for c in ("good1", "bad", "good2"):
                        ctx.candidate(c)
                if s == "gevurah":
                    ctx.arm("logic-check")
                    for c in ctx["candidates"]:
                        if c == "bad":
                            ctx.reject(c, "fails the logic check")
                if s == "tiferet" and tiferet_saw is not None:
                    tiferet_saw.append(list(ctx["candidates"]))
                if s == "hod":
                    ctx["confidence"] = 0.9
                if s == "malchut" and answer is not None:
                    ctx["answer"] = answer
            fn.__name__ = "st_" + s
            return fn
        t.stage(s)(mk())


class TestYosher(HomeCase):
    def test_gevurah_rejects_and_tiferet_never_sees_it(self):
        t = self.tree()
        seen, saw = [], []
        full_tree(t, seen, saw)
        ctx = t.run("what is 6*7?", kind="math")
        self.assertEqual(seen, list(SEFIROT))
        self.assertEqual(saw, [["good1", "good2"]])
        self.assertEqual(ctx["answer"], "42")
        self.assertEqual(ctx["verdict"], "OK")
        self.assertEqual(ctx["vessel"], "inner")
        rej = [k for k in ctx["klipot"] if k["kind"] == "rejected"]
        self.assertEqual(len(rej), 1)
        self.assertEqual(rej[0]["item"], "bad")
        self.assertEqual(rej[0]["sefirah"], "gevurah")
        self.assertIn(["logic-check", "math"], ctx["arms"])
        self.assertEqual(len(self.lines("ledger.jsonl")), 1)
        row = json.loads(self.lines("ledger.jsonl")[0])
        for k in ("seq", "t", "mind", "run", "kind", "vessel", "rounds", "returns", "stages", "klipot_n",
                  "confidence", "verdict", "joules", "joules_source", "q_sha", "answer_sha"):
            self.assertIn(k, row)
        self.assertEqual(row["v"], "ledger-1-mind")
        self.assertEqual(row["klipot_n"], 1)

    def test_gevurah_failing_blocks_unchecked(self):
        t = self.tree()
        saw = []
        t.stage("chesed")(lambda ctx: [ctx.candidate(c) for c in ("a", "b")])

        @t.stage("gevurah")
        def gev(ctx):
            ctx.allow("a")
            raise RuntimeError("checker died")

        t.stage("tiferet")(lambda ctx: saw.append(list(ctx["candidates"])))
        t.stage("malchut")(lambda ctx: ctx.__setitem__("answer", "x"))
        t.run("q", vessel="inner")
        self.assertEqual(saw, [["a"]])

    def test_vessels_nest(self):
        t = self.tree()
        ran = []
        t.stage("chesed", "inner")(lambda ctx: ran.append("inner"))
        t.stage("chesed", "middle")(lambda ctx: ran.append("middle"))
        t.stage("chesed", "outer")(lambda ctx: ran.append("outer"))
        t.stage("malchut")(lambda ctx: ctx.__setitem__("answer", "x"))
        t.run("q", vessel="inner")
        t.run("q", vessel="middle")
        t.run("q", vessel="outer")
        self.assertEqual(ran, ["inner", "inner", "middle", "inner", "middle", "outer"])


class TestClimb(HomeCase):
    def _tree(self, **kw):
        t = self.tree(**kw)
        self.deep = []
        t.stage("chesed", "middle")(lambda ctx: self.deep.append(ctx["round"]))
        t.stage("hod")(lambda ctx: ctx.__setitem__("confidence", 0.95))
        t.stage("malchut")(lambda ctx: ctx.__setitem__("answer", "answer at " + ctx["vessel"]))

        @t.station("malchut")
        def final(ctx):
            ok = ctx["vessel"] != "inner"
            return ok, 0.95 if ok else 0.2, "too shallow"
        return t

    def test_vessel_climb_inner_rejects_middle_passes(self):
        t = self._tree(max_returns=0)
        ctx = t.run("hard question")
        self.assertEqual(ctx["vessel"], "middle")
        self.assertEqual(ctx["round"], 2)
        self.assertEqual(ctx["verdict"], "OK")
        self.assertEqual(ctx["answer"], "answer at middle")
        self.assertEqual(self.deep, [2])                # the middle-vessel stage ran only in the second igul
        self.assertEqual(ctx["climbs"], 1)

    def test_explicit_vessel_does_not_climb(self):
        t = self._tree(max_returns=0)
        ctx = t.run("hard question", vessel="inner")
        self.assertEqual(ctx["vessel"], "inner")
        self.assertEqual(ctx["verdict"], "REJECTED")
        self.assertEqual(ctx["answer"], "answer at inner")

    def test_climb_with_returns_first(self):
        t = self._tree(max_returns=2)
        ctx = t.run("hard question")
        self.assertEqual(ctx["vessel"], "middle")
        self.assertEqual(ctx["returns"], 2)            # both spent at inner, then the climb
        self.assertEqual(ctx["verdict"], "OK")


class TestOrChozer(HomeCase):
    def _tree(self, seen, max_returns, budget=None, station="malchut"):
        t = self.tree(max_returns=max_returns, budget_joules=budget)
        for s in SEFIROT:
            def fn(ctx, s=s):
                seen.append(s)
                t.meter.remote("llm", 1.0)               # 100 J measured per stage
                if s == "malchut":
                    ctx["answer"] = "a"
            t.stage(s)(fn)
        t.station(station)(lambda ctx: (False, 0.1, "never good enough"))
        return t

    def test_aviut_order_and_bound(self):
        seen = []
        t = self._tree(seen, max_returns=2)
        ctx = t.run("q", vessel="inner")
        self.assertEqual(seen, list(SEFIROT) + list(SEFIROT[6:]) + list(SEFIROT[3:]))
        rets = [x for x in ctx["trace"] if "return" in x]
        self.assertEqual([x["return"] for x in rets], [1, 2, None])
        self.assertEqual(rets[-1]["blocked"], "max_returns")
        self.assertEqual(ctx["returns"], 2)
        self.assertEqual(ctx["verdict"], "REJECTED")
        self.assertEqual(ctx["returned"]["aviut"], 2)

    def test_aviut_reaches_three_then_stays(self):
        seen = []
        t = self._tree(seen, max_returns=4)
        ctx = t.run("q", vessel="inner")
        self.assertEqual([x["return"] for x in ctx["trace"] if "return" in x], [1, 2, 3, 3, None])
        self.assertEqual(len(seen), 10 + 4 + 7 + 10 + 10)

    def test_station_after_binah_climbs_to_chabad(self):
        seen = []
        t = self._tree(seen, max_returns=1, station="binah")
        ctx = t.run("q", vessel="inner")
        self.assertEqual([x["return"] for x in ctx["trace"] if "return" in x], [3, None])
        self.assertEqual(seen[:6], ["keter", "chochmah", "binah", "keter", "chochmah", "binah"])

    def test_budget_bounds_returns(self):
        seen = []
        t = self._tree(seen, max_returns=5, budget=1500.0)
        ctx = t.run("q", vessel="inner")
        rets = [x for x in ctx["trace"] if "return" in x]
        # 1000 J first pass; redo NeHYM costs 400 J (fits in 500); redo from ChaGaT 700 J > 100 J left
        self.assertEqual([x["return"] for x in rets], [1, None])
        self.assertEqual(rets[-1]["blocked"], "budget")
        self.assertAlmostEqual(ctx["joules"], 1400.0, delta=1.0)
        # remote measured + CPU estimated (the CPU part can round to 0 s on a coarse Windows thread clock)
        self.assertIn(ctx["joules_source"], ("mixed", "measured"))


class TestKlipotAndTiku(HomeCase):
    def test_raising_stage_is_klipa_run_still_answers(self):
        t = self.tree()

        @t.stage("chochmah")
        def flash(ctx):
            raise ValueError("boom")

        t.stage("malchut")(lambda ctx: ctx.__setitem__("answer", "still here"))
        ctx = t.run("q")
        self.assertEqual(ctx["answer"], "still here")
        ex = [k for k in ctx["klipot"] if k["kind"] == "exception"]
        self.assertEqual(len(ex), 1)
        self.assertEqual(ex[0]["sefirah"], "chochmah")
        self.assertEqual(ex[0]["detail"], "ValueError: boom")
        rows = [json.loads(x) for x in self.lines("klipot.jsonl")]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["klipa"], "exception")
        self.assertEqual(rows[0]["question"], "q")

    def test_long_exception_detail_truncated(self):
        t = self.tree()
        t.stage("keter")(lambda ctx: (_ for _ in ()).throw(RuntimeError("x" * 5000)))
        ctx = t.run("q")
        self.assertLessEqual(len(ctx["klipot"][0]["detail"]), 300)

    def test_no_answer_is_tiku(self):
        t = self.tree()
        t.stage("keter")(lambda ctx: None)
        ctx = t.run("unanswerable")
        self.assertEqual(ctx["verdict"], "TIKU")
        self.assertIn("אני לא יודע", ctx["answer"])
        self.assertIn("I do not know", ctx["answer"])
        self.assertLess(ctx["answer"].index("אני"), ctx["answer"].index("I do not know"))

    def test_malchut_raises_gives_tiku_without_exception_text(self):
        t = self.tree()

        @t.stage("malchut")
        def speak(ctx):
            raise KeyError("secret-internal-detail")

        ctx = t.run("q")
        self.assertEqual(ctx["verdict"], "TIKU")
        self.assertNotIn("secret-internal-detail", ctx["answer"])
        self.assertIn("malchut", ctx["answer"])

    def test_husk_quantile_and_ledger(self):
        t = self.tree()
        kept_box = []

        @t.stage("binah")
        def take_apart(ctx):
            items = ["s%d" % i for i in range(10)]
            score = {"s%d" % i: float(i) for i in range(10)}
            kept_box.append(t.husk(ctx, "binah", items, lambda x: score[x], q=0.2))

        t.stage("malchut")(lambda ctx: ctx.__setitem__("answer", "x"))
        ctx = t.run("q")
        self.assertEqual(kept_box[0], ["s%d" % i for i in range(2, 10)])
        rows = [json.loads(x) for x in self.lines("klipot.jsonl")]
        self.assertEqual(sorted(r["item"] for r in rows if r["klipa"] == "husk"), ["s0", "s1"])
        self.assertEqual(len([k for k in ctx["klipot"] if k["kind"] == "husk"]), 2)

    def test_husk_min_keep_and_small(self):
        t = self.tree()
        from etzmind.tree import Ctx
        c = Ctx(kind="k")
        self.assertEqual(t.husk(c, "binah", ["a", "b"], [1.0, 0.0], q=0.9), ["a"])
        self.assertEqual(t.husk(c, "binah", ["a", "b", "c", "d"], [1, 2, 3, 4], q=0.2), ["a", "b", "c", "d"])
        self.assertEqual(t.husk(c, "binah", ["only"], [0.0], q=1.0), ["only"])
        self.assertEqual(len(self.lines("klipot.jsonl")), 1)      # standalone ctx writes at once


class TestFeedback(HomeCase):
    def test_feedback_from_new_tree_instance(self):
        t1 = self.tree()
        seen = []
        full_tree(t1, seen)
        ctx = t1.run("6*7", kind="math")
        run_id = ctx["run"]
        del t1
        t2 = Tree("testmind", self.home, meter=meter(), seed=3)       # a later process: no stages at all
        res = t2.feedback(run_id, 1.0, "exam")
        self.assertTrue(res["ok"], res)
        self.assertFalse(t2.feedback(run_id, 1.0, "exam")["ok"])     # same grader twice: refused
        del t2
        t3 = Tree("testmind", self.home, meter=meter())
        self.assertEqual(t3.trust.n("logic-check", "math"), 1.0)
        self.assertGreater(t3.trust.mean("logic-check", "math"), 0.5)
        self.assertEqual(t3.counters["graded"], 1)
        self.assertEqual(t3.shells.read("math")[0], (1.0, 1))
        self.assertEqual(t3.shells.read("all")[0], (1.0, 1))
        self.assertFalse(t3.feedback("no-such-run", 1.0, "exam")["ok"])

    def test_rejected_attempt_arms_get_zero(self):
        t = self.tree(max_returns=2)
        t.stage("keter")(lambda ctx: ctx.arm("reader"))

        @t.stage("malchut")
        def speak(ctx):
            ctx.arm("speaker-%d" % ctx["returns"])
            ctx["answer"] = "a%d" % ctx["returns"]

        t.station("malchut")(lambda ctx: (ctx["returns"] >= 1, 0.9, "first try is sloppy"))
        ctx = t.run("q", vessel="inner", kind="k")
        self.assertEqual(ctx["answer"], "a1")
        self.assertEqual(sorted(a for a, _ in ctx["arms"]), ["reader", "speaker-1"])
        t.feedback(ctx["run"], 1.0, "exam")
        self.assertEqual(t.trust.t["reader|k"], [1.0, 0.0])
        self.assertEqual(t.trust.t["speaker-1|k"], [1.0, 0.0])
        self.assertEqual(t.trust.t["speaker-0|k"], [0.0, 1.0])

    def test_calibrator_refit_every_10(self):
        t = self.tree()
        t.stage("hod")(lambda ctx: ctx.__setitem__("confidence", ctx["c"]))
        t.stage("malchut")(lambda ctx: ctx.__setitem__("answer", "x"))
        runs = []
        for i in range(25):
            c = 0.9 if i % 2 else 0.6
            runs.append((t.run("q%d" % i, vessel="inner", c=c)["run"], c))
        for i, (r, c) in enumerate(runs[:19]):
            t.feedback(r, 1.0 if c == 0.9 else 0.0, "exam")
        self.assertFalse(t.calibrator.xs)                 # 19 graded: not refitted since 10 (< min_n then)
        t.feedback(runs[19][0], 1.0, "exam")
        self.assertTrue(t.calibrator.xs)                  # the 20th grade refits with 20 pairs
        self.assertAlmostEqual(t.calibrator.apply(0.6), 0.0)
        st = t.stats()
        self.assertEqual(st["calibration"]["n"], 20)
        self.assertTrue(st["calibration"]["fitted"])

    def test_grade_written_by_other_process_not_lost(self):
        a = self.tree()
        a.stage("malchut")(lambda ctx: (ctx.arm("m"), ctx.__setitem__("answer", "x")))
        r = a.run("q", kind="k")["run"]
        b = Tree("testmind", self.home, meter=meter())          # another process grades while `a` lives
        b.feedback(r, 1.0, "exam")
        a.save("later")                                          # `a` saves after `b`: must not lose b's grade
        c = Tree("testmind", self.home, meter=meter())
        self.assertEqual(c.trust.n("m", "k"), 1.0)
        self.assertEqual(c.counters["graded"], 1)


class TestResume(HomeCase):
    def _t(self):
        t = self.tree()
        t.stage("malchut")(lambda ctx: (ctx.arm("m"), ctx.__setitem__("answer", "x")))
        return t

    def test_kill_and_resume(self):
        t = self._t()
        for i in range(10):
            t.run("q%d" % i)
        del t                                    # "killed": no clean save; autosave every 5 already ran twice
        t2 = self._t()
        self.assertEqual(t2.counters["answers"], 10)
        for i in range(3):
            t2.run("r%d" % i)
        t2.keep._save_on_signal(15)              # what SIGTERM does (then the previous handler runs)
        t3 = self._t()
        self.assertEqual(t3.counters["answers"], 13)
        seqs = [json.loads(x)["seq"] for x in self.lines("ledger.jsonl")]
        self.assertEqual(seqs, list(range(1, 14)))
        man = json.loads(self.text(os.path.join("ckpt", "MANIFEST.json")))
        self.assertEqual(man["why"], "signal-15")

    def test_corrupt_newest_checkpoint_falls_back(self):
        t = self._t()
        for i in range(10):
            t.run("q%d" % i)
        with open(self.path(os.path.join("ckpt", "testmind.ckpt")), "wb") as f:
            f.write(b"{half a file")
        t2 = self._t()
        self.assertEqual(t2.counters["answers"], 5)  # the previous rotation

    def test_signal_install_main_thread_only(self):
        import signal
        self._t()
        self.assertIs(signal.getsignal(signal.SIGINT), keepmod._on_signal)
        out = []
        th = threading.Thread(target=lambda: out.append(keepmod.install_signals()))
        th.start()
        th.join()
        self.assertEqual(out, [False])
        th = threading.Thread(target=lambda: out.append(Tree("thr", os.path.join(self.home, "thr"),
                                                             meter=meter()).mind))
        th.start()
        th.join()
        self.assertEqual(out[-1], "thr")         # a Tree built in an HTTP thread does not crash


class TestThreads(HomeCase):
    def test_two_threads_fifty_runs(self):
        t = self.tree()

        @t.stage("chesed")
        def work(ctx):
            ctx.arm("w")
            t.meter.remote("llm", 0.01)

        t.stage("malchut")(lambda ctx: ctx.__setitem__("answer", ctx["question"]))
        errs = []

        def worker(n):
            try:
                for i in range(50):
                    c = t.run("%s-%d" % (n, i))
                    assert c["answer"] == "%s-%d" % (n, i)
            except Exception as e:
                errs.append(e)

        ths = [threading.Thread(target=worker, args=(n,)) for n in ("a", "b")]
        for x in ths:
            x.start()
        for x in ths:
            x.join()
        self.assertEqual(errs, [])
        self.assertEqual(t.counters["answers"], 100)
        rows = [json.loads(x) for x in self.lines("ledger.jsonl")]
        self.assertEqual(sorted(r["seq"] for r in rows), list(range(1, 101)))
        self.assertEqual(len(set(r["run"] for r in rows)), 100)
        self.assertEqual(json.loads(self.text("progress.json"))["answers"], 100)
        self.assertEqual(len(self.lines("pending.jsonl")), 100)
        rep = t.meter.report()
        self.assertAlmostEqual(rep["by_label"]["chesed"]["measured_j"], 100 * 0.01 * 100.0, places=6)
        self.assertAlmostEqual(sum(v["joules"] for v in rep["by_label"].values()), rep["joules"], places=6)
        t2 = Tree("testmind", self.home, meter=meter())
        self.assertEqual(t2.counters["answers"], 100)   # 100 % 5 == 0: the last autosave holds all


class TestExploreFalse(HomeCase):
    def test_changes_no_state(self):
        t = self.tree()
        draws = []

        @t.stage("chesed")
        def pick(ctx):
            ctx.arm("x")
            draws.append(t.rank(ctx, ["x", "y"]))

        t.stage("binah")(lambda ctx: (_ for _ in ()).throw(ValueError("klipa in an exam")))
        t.stage("malchut")(lambda ctx: ctx.__setitem__("answer", "x"))
        for i in range(4):
            t.feedback(t.run("warm%d" % i, kind="k")["run"], 1.0, "exam")
        before = json.dumps(t._state(), sort_keys=True)
        rng = t.trust.rng.getstate()
        files = {n: os.path.getsize(os.path.join(self.home, n)) for n in os.listdir(self.home)
                 if os.path.isfile(os.path.join(self.home, n))}
        man = self.text(os.path.join("ckpt", "MANIFEST.json"))
        draws.clear()
        for i in range(6):
            c = t.run("exam%d" % i, explore=False, kind="k")
            self.assertEqual(c["answer"], "x")
        self.assertEqual(json.dumps(t._state(), sort_keys=True), before)
        self.assertEqual(t.trust.rng.getstate(), rng)               # no Thompson draws
        self.assertEqual(draws, [["x", "y"]] * 6)                   # means, deterministic
        files2 = {n: os.path.getsize(os.path.join(self.home, n)) for n in os.listdir(self.home)
                  if os.path.isfile(os.path.join(self.home, n))}
        self.assertEqual(files2, files)
        self.assertEqual(self.text(os.path.join("ckpt", "MANIFEST.json")), man)
        self.assertFalse(t.feedback(c["run"], 1.0, "exam")["ok"])


class TestDiaryStats(HomeCase):
    def test_diary_and_stats(self):
        t = self.tree()
        t.stage("hod")(lambda ctx: ctx.__setitem__("confidence", 0.7))
        t.stage("malchut")(lambda ctx: (ctx.arm("m"), ctx.__setitem__("answer", "x")))
        rs = [t.run("q%d" % i)["run"] for i in range(3)]
        t.feedback(rs[0], 0.2, "exam")
        t.feedback(rs[1], 1.0, "exam")
        d = t.keep.diary()
        self.assertEqual(d["answers"], 3)
        self.assertEqual(d["graded"], 2)
        self.assertEqual(d["right"], 1)
        self.assertEqual(d["good_point"]["run"], rs[1])
        t.keep.diary()
        self.assertEqual(len(self.lines("diary.jsonl")), 1)          # one line per day, replaced
        st = t.stats()
        self.assertEqual(st["counters"]["answers"], 3)
        self.assertEqual(st["trust"][0]["arm"], "m")
        self.assertEqual(st["joules_per_answer"]["n"], 3)
        prog = json.loads(self.text("progress.json"))
        self.assertEqual(prog["graded"], 2)


if __name__ == "__main__":
    unittest.main()
