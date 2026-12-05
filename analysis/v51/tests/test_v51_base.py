"""Unit tests for analysis/v5 (python -I -m unittest discover -s analysis/v51/tests -v)."""
import math, os, sys, unittest
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from v51lib import estimators as es, lit, d3  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "..", "..", "v3d"))
from v3dlib import core as c3  # noqa: E402


class DoubleRatio(unittest.TestCase):
    def test_known_double_ratio_and_cancellation(self):
        rng = np.random.default_rng(1)
        n = 400
        fc = 10 ** rng.uniform(3, 4, n)
        # object-to-object WDM/CDM scatter common to both definitions (must cancel exactly)
        common = np.exp(rng.normal(-0.2, 0.3, n))
        fw = fc * common
        ec = 0.6 * fc
        ew = 0.6 * 1.1 * fw            # exclusive/FoF higher by exactly 10 per cent in WDM
        d = es.double_ratio(ew, fw, ec, fc, np.random.default_rng(2), 500)
        self.assertAlmostEqual(d["ratio"], 1.1, 10)
        self.assertLess(d["hi"] - d["lo"], 1e-9)       # no scatter left after cancellation
        self.assertEqual(d["n"], n)
        # the ratio of medians does not cancel the scatter in general
        self.assertTrue(d["bracketed"])

    def test_median_of_ratios_differs_from_ratio_of_medians(self):
        a = np.array([1.0, 1.0, 1.0, 2.0, 2.0]); b = np.array([2.0, 2.0, 1.0, 1.0, 1.0])
        one = np.ones(5)
        d = es.double_ratio(a, b, one, one, np.random.default_rng(0), 200, min_n=5)
        self.assertAlmostEqual(d["ratio"], 1.0)                      # median of a/b = median(0.5,0.5,1,2,2)
        self.assertAlmostEqual(d["ratio_of_medians"], 1.0)
        a2 = np.array([1.0, 1.0, 3.0, 3.0, 3.0]); b2 = np.array([3.0, 3.0, 1.0, 2.0, 2.0])
        d2_ = es.double_ratio(a2, b2, one, one, np.random.default_rng(0), 200, min_n=5)
        self.assertAlmostEqual(d2_["ratio"], 1.5)                     # median(1/3,1/3,3,1.5,1.5)
        self.assertAlmostEqual(d2_["ratio_of_medians"], 1.5)          # 3/2
        a3 = np.array([1.0, 2.0, 4.0, 8.0, 16.0]); b3 = np.array([16.0, 1.0, 2.0, 4.0, 8.0])
        d3_ = es.double_ratio(a3, b3, one, one, np.random.default_rng(0), 200, min_n=5)
        self.assertAlmostEqual(d3_["ratio"], 2.0)                     # ratios 1/16,2,2,2,2
        self.assertAlmostEqual(d3_["ratio_of_medians"], 1.0)          # 4/4

    def test_min_n_suppression(self):
        d = es.double_ratio(np.ones(9), np.ones(9), np.ones(9), np.ones(9), np.random.default_rng(0), 100)
        self.assertIsNone(d["ratio"])
        self.assertIn("suppressed", d["status"])

    def test_block_bootstrap_wider_for_correlated_blocks(self):
        rng = np.random.default_rng(3)
        nb, per = 20, 30
        blk = np.repeat(np.arange(nb), per)
        lr = np.repeat(rng.normal(0, 0.2, nb), per) + rng.normal(0, 0.01, nb * per)
        one = np.ones(len(lr))
        d = es.double_ratio(np.exp(lr), one, one, one, np.random.default_rng(4), 1000, units=blk)
        wo = math.log(d["boot"]["obj"]["hi"] / d["boot"]["obj"]["lo"])
        wb = math.log(d["boot"]["block"]["hi"] / d["boot"]["block"]["lo"])
        self.assertGreater(wb, 2 * wo)

    def test_weighted_median_equals_expanded_median(self):
        rng = np.random.default_rng(5)
        v = np.sort(rng.normal(size=12))
        w = rng.integers(0, 4, size=(50, 12)).astype(float)
        w[w.sum(1) == 0, 0] = 1
        wm = es.weighted_medians(v, w)
        for i in range(50):
            self.assertAlmostEqual(wm[i], np.median(np.repeat(v, w[i].astype(int))), 12)

    def test_sign_and_wilcoxon(self):
        self.assertAlmostEqual(es.binom_two_sided_p(10, 10), 2 * 0.5 ** 10)
        self.assertEqual(es.binom_two_sided_p(5, 10), 1.0)
        x = np.r_[np.arange(1, 21)]
        self.assertLess(es.wilcoxon_p(x), 1e-3)
        self.assertGreater(es.wilcoxon_p(np.r_[x, -x]), 0.99)


class Gates(unittest.TestCase):
    def test_gate_quantile(self):
        good = dict(best=1.0, lo=0.9, hi=1.1, status="ok", frac_bracketed=0.99)
        self.assertTrue(es.gate_quantile(good, 50)[0])
        self.assertFalse(es.gate_quantile(dict(good, status="above", best=None), 50)[0])
        self.assertFalse(es.gate_quantile(dict(good, frac_bracketed=0.6), 50)[0])
        self.assertFalse(es.gate_quantile(dict(good, best=1.2), 50)[0])          # outside own interval
        self.assertFalse(es.gate_quantile(dict(good, lo=1.0, hi=1.0), 50)[0])    # zero width
        self.assertFalse(es.gate_quantile(good, 2)[0])                           # n_cdm < 10

    def test_gate_value(self):
        self.assertFalse(es.gate_value(1, 0.0)[0])
        self.assertFalse(es.gate_value(30, 0.0)[0])
        self.assertTrue(es.gate_value(30, 0.1)[0])


class Universality(unittest.TestCase):
    def _curves(self, drift, seed):
        rng = np.random.default_rng(seed)
        nb, nboot, nm = 8, 600, 4
        f = np.linspace(0.2, 0.9, nb)
        t = np.log10([300, 1000, 3000, 10000])
        shared = rng.normal(0, 0.02, (nboot, nb))           # common (shared phases) fluctuation
        truth_noise = rng.normal(0, 0.02, nb)               # the realised common fluctuation
        cl = []
        for m in range(nm):
            own = rng.normal(0, 0.01, (nboot, nb))
            y = f + drift * (t[m] - t.mean()) + truth_noise + rng.normal(0, 0.01, nb)
            cl.append(dict(y=y, yb=y + shared + own, use=np.ones(nb, bool)))
        return cl, t

    def test_null_and_drift(self):
        cl, t = self._curves(0.0, 1)
        u = es.gls_universality(cl, t)
        self.assertEqual(u["status"], "ok")
        self.assertGreater(u["collapse"]["p"], 0.001)
        self.assertLess(abs(u["drift"]["z"]), 4)
        cl, t = self._curves(0.08, 2)
        u = es.gls_universality(cl, t)
        self.assertGreater(abs(u["drift"]["z"]), 5)
        self.assertGreater(abs(u["slope_paired_boot"]["z"]), 5)
        self.assertAlmostEqual(u["drift"]["beta"], 0.08, delta=0.02)

    def test_shared_noise_cancels_in_paired_test(self):
        # large common fluctuation, tiny drift: paired covariance must still see the drift
        rng = np.random.default_rng(7)
        nb, nboot = 6, 800
        t = np.log10([1000, 3000])
        shared = rng.normal(0, 0.2, (nboot, nb))
        base = np.full(nb, 0.5)
        cl = []
        for m in range(2):
            y = base + 0.05 * (t[m] - t.mean())
            cl.append(dict(y=y, yb=y + shared + rng.normal(0, 0.003, (nboot, nb)), use=np.ones(nb, bool)))
        u = es.gls_universality(cl, t)
        self.assertGreater(u["drift"]["z"], 5)

    def test_holm(self):
        adj = es.holm([0.01, 0.04, None, 0.03])
        self.assertAlmostEqual(adj[0], 0.03)
        self.assertAlmostEqual(adj[3], 0.06)
        self.assertAlmostEqual(adj[1], 0.06)
        self.assertIsNone(adj[2])

    def test_seed_trend_and_t(self):
        r = es.seed_trend({i: v for i, v in enumerate([1.0, 1.2, 0.8, 1.1, 0.9])})
        self.assertAlmostEqual(r["mean"], 1.0)
        self.assertLess(r["p_t"], 1e-3)
        self.assertAlmostEqual(es.t_two_sided_p(2.262157, 9), 0.05, 4)
        self.assertAlmostEqual(es.chi2_sf(3.841459, 1), 0.05, 5)


class Thresholds(unittest.TestCase):
    def test_excl_with_threshold(self):
        mc = np.array([100.0, 50.0, -1.0])
        g = np.array([0, 0, 0, 1, 2])
        m = np.array([20.0, 30.0, 80.0, 19.99999, 40.0])
        self.assertEqual(es.excl_with_threshold(mc, g, m, 20.0).tolist(), [100.0, 50.0, -1.0])   # native: nothing added (rounding tolerance)
        self.assertEqual(es.excl_with_threshold(mc, g, m, 50.0).tolist(), [150.0, 50.0 + 19.99999, -1.0])
        self.assertEqual(es.excl_with_threshold(mc, g, m, np.array([1e9, 0, 0])).tolist(), [230.0, 50.0, -1.0])

    def test_fsub(self):
        f = es.fsub_above(np.array([1000.0, 100.0]), np.array([0, 0, 1]), np.array([30.0, 5.0, 10.0]), 0.02)
        self.assertAlmostEqual(f[0], 0.03); self.assertAlmostEqual(f[1], 0.10)


class NFW(unittest.TestCase):
    def test_concentration_inversions(self):
        for c in (3.0, 5.0, 12.0):   # (Vmax/V200 relation needs r_max = 2.16 r_s < r200)
            v2 = 0.216217 * c / d3.nfw_m(c)
            self.assertAlmostEqual(d3.nfw_c_from_vratio(v2), c, 4)
            # half-mass radius of an NFW halo
            lo, hi = 1e-4, 1.0
            for _ in range(80):
                x = 0.5 * (lo + hi)
                if d3.nfw_m(c * x) / d3.nfw_m(c) < 0.5:
                    lo = x
                else:
                    hi = x
            self.assertAlmostEqual(d3.nfw_c_from_rhalf(x), c, 3)
        # lower concentration -> lower M200c/M200m
        self.assertLess(d3.nfw_m200c_over_m200m(4.0, 0.3), d3.nfw_m200c_over_m200m(8.0, 0.3))
        self.assertTrue(0.6 < d3.nfw_m200c_over_m200m(6.0, 0.3) < 0.85)


class C6C7(unittest.TestCase):
    def test_fit_radius_3d(self):
        fr = dict(status="ok", M50=8.762, M20=1.0, M80=27.0, R50=math.sqrt(8.762))
        c3.fix_fit_radius_3d(fr)
        self.assertAlmostEqual(fr["R50"], 8.762 ** (1 / 3))
        self.assertAlmostEqual(fr["R80"], 3.0)

    def test_literature_table(self):
        rows = lit.table()
        labels = [r["label"] for r in rows]
        self.assertIn("3D Lovell 2020, centrals", labels)
        cz = [r for r in rows if "marginal" in r["label"]]
        self.assertTrue(cz and not cz[0]["include"])
        for r in rows:
            self.assertTrue(r["finder"] and r["mass_definition"] and r["sample"])
        lo, hi, _ = lit.published_r50_range(rows)
        self.assertGreater(lo, 1.0)          # the 0.77 plug-in floor is gone


if __name__ == "__main__":
    unittest.main()


class Combined(unittest.TestCase):
    def test_combined_median_hierarchical(self):
        rng = np.random.default_rng(0)
        # five seeds with different true offsets: the hierarchical interval must reflect the seed scatter
        offs = [0.00, 0.02, 0.04, 0.06, 0.08]
        g = [(o + rng.normal(0, 0.002, 200), np.arange(200) % 16) for o in offs]
        c = es.combined_median(g, np.random.default_rng(1), 400)
        self.assertEqual(c["n"], 1000); self.assertEqual(c["n_seeds"], 5)
        self.assertAlmostEqual(math.log(c["ratio"]), 0.04, delta=0.01)
        self.assertGreater(math.log(c["hi"] / c["lo"]), 0.02)        # seed scatter dominates
        one = es.combined_median(g[:1], np.random.default_rng(1), 400)
        self.assertLess(math.log(one["hi"] / one["lo"]), 0.005)     # single seed: block bootstrap only
        self.assertIsNone(es.combined_median([(np.zeros(5), np.arange(5))], np.random.default_rng(0), 50)["ratio"])
