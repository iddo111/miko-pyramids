import unittest

from etzmind import stats
from etzmind.shells import Shells


class TestShells(unittest.TestCase):
    def test_dyadic_ranges_exact(self):
        sh = Shells()
        for k in range(1, 16):                      # oldest 0.01 ... newest 0.15
            sh.push("q", k / 100.0)
        r = sh.read("q")
        self.assertEqual(len(r), 10)
        self.assertAlmostEqual(r[0][0], 0.15)
        self.assertEqual(r[0][1], 1)
        self.assertAlmostEqual(r[1][0], (0.14 + 0.13) / 2)
        self.assertEqual(r[1][1], 2)
        self.assertAlmostEqual(r[2][0], (0.12 + 0.11 + 0.10 + 0.09) / 4)
        self.assertEqual(r[2][1], 4)
        self.assertAlmostEqual(r[3][0], sum(k / 100.0 for k in range(1, 9)) / 8)
        self.assertEqual(r[3][1], 8)
        self.assertEqual(r[4], (None, 0))
        self.assertAlmostEqual(sh.drift("q"), 0.12 - 0.045)
        self.assertIsNone(sh.drift("nothing"))
        self.assertEqual(sh.read("nothing"), [(None, 0)] * 10)

    def test_ring_and_state(self):
        sh = Shells()
        for k in range(3000):
            sh.push("a", k % 2)
        self.assertEqual(len(sh.h["a"]), 1024)
        self.assertEqual(sum(c for _, c in sh.read("a")), 1023)
        self.assertEqual(sh.read("a")[9][1], 512)
        sh2 = Shells.from_state(sh.state())
        self.assertEqual(sh2.read("a"), sh.read("a"))
        self.assertEqual(Shells(n_shells=3).read("x"), [(None, 0)] * 3)

    def test_clamp(self):
        sh = Shells()
        sh.push("k", 5)
        sh.push("k", -1)
        self.assertEqual(list(sh.h["k"]), [0.0, 1.0])


class TestTrust(unittest.TestCase):
    def test_shrink(self):
        t = stats.TrustTable(seed=1)
        for _ in range(10):
            t.update("A", "x", 1.0)
        self.assertAlmostEqual(t.mean("A", "x"), 11 / 12)
        # thin context "y": the global record (10 right) lends shrink=4 pseudo-counts -> Beta(5, 1)
        self.assertAlmostEqual(t.mean("A", "y"), 5 / 6)
        self.assertAlmostEqual(t.mean("A"), 11 / 12)
        self.assertEqual(t.n("A", "y"), 0)

    def test_rank(self):
        t = stats.TrustTable(seed=1)
        for _ in range(10):
            t.update("A", "x", 1.0)
        for i in range(10):
            t.update("B", "x", i % 2)
        self.assertEqual(t.rank(["B", "A"], "x", explore=False), ["A", "B"])
        # with cost: A 11/12 / sqrt(100) = 0.092 < B 6/12 / 1 = 0.5
        self.assertEqual(t.rank(["A", "B"], "x", cost={"A": 100.0, "B": 1.0}, explore=False), ["B", "A"])
        wins = sum(1 for _ in range(200) if t.rank(["A", "B"], "x")[0] == "A")
        self.assertGreater(wins, 150)
        t2 = stats.TrustTable.from_state(t.state())
        self.assertAlmostEqual(t2.mean("B", "x"), t.mean("B", "x"))


if __name__ == "__main__":
    unittest.main()
