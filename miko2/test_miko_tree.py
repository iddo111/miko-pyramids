# -*- coding: utf-8 -*-
"""phase B: the court, typed values, the malchut station (no network)."""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("ETZMIND_PATH", os.path.expanduser("~/david-minds-stage"))
import miko_tree as T  # noqa: E402


class Court(unittest.TestCase):
    def test_typed_values(self):
        self.assertEqual(T.typed_values("ספר של הסופר הרוסי לב טולסטוי.", "person"), [("טולסטוי", "לב טולסטוי")])
        self.assertEqual([k for k, _ in T.typed_values("invented in 1947 by John Bardeen and Walter Brattain", "person")],
                         ["bardeen", "brattain"])
        self.assertEqual(T.typed_values("יש 46 כרומוזומים מאז 1956", "number"), [("46", "46")])

    def test_independent_groups_and_mirrors(self):
        ctx = {"types": ["year"], "kind": "when"}
        s = "The transistor was demonstrated in December 1947 at Bell Laboratories in New Jersey."
        one = [{"claim": s, "url": "https://en.wikipedia.org/wiki/A", "verified": True},
               {"claim": s, "url": "https://en.wikipedia.org/wiki/B", "verified": True}]
        _, p1 = T.court(ctx, one)
        mirror = one[:1] + [{"claim": s, "url": "https://wikiwand.com/en/A", "verified": True}]
        _, pm = T.court(ctx, mirror)
        two = one[:1] + [{"claim": "It was first shown in 1947 by Bell Labs researchers.",
                          "url": "https://www.computerhistory.org/x", "verified": True}]
        _, p2 = T.court(ctx, two)
        self.assertAlmostEqual(p1, pm, places=3)      # a mirror is not a second witness
        self.assertGreater(p2, p1)                    # a second independent site is

    def test_disagreement_lowers_and_is_named(self):
        ctx = {"types": ["year"], "kind": "when"}
        c = [{"claim": "It opened in 1925 on Mount Scopus.", "url": "https://he.wikipedia.org/wiki/x", "verified": True},
             {"claim": "It opened in 1918 according to this page.", "url": "https://example.com/y", "verified": True}]
        res, p = T.court(ctx, c)
        self.assertLess(p, 0.6)
        self.assertEqual(len(res["year"]), 2)

    def test_summary_tokens(self):
        self.assertEqual(T.summary_tokens("ב-1947 הציגו ג'ון ברדין ו-Walter"), ["1947", "Walter", "ג'ון"])


if __name__ == "__main__":
    unittest.main()
