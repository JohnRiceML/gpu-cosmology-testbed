"""Unit tests for the v5.1 estimators (python -I -m unittest discover -s analysis/v51/tests -v)."""
import math, os, sys, unittest
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "v3d"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "v4"))
from v51lib import estimators as es  # noqa: E402
import extras_v51 as ex  # noqa: E402


def sample(n=300, seed=1, frac_zero=0.4, shift=0.08):
    rng = np.random.default_rng(seed)
    fc = 10 ** rng.uniform(2.5, 3.5, n)
    fw = fc * np.exp(rng.normal(-0.2, 0.2, n))
    sub = rng.random(n) > frac_zero
    ec = fc * np.where(sub, 0.7, 1.0)
    ew = fw * np.where(sub, 0.7 * np.exp(rng.normal(shift, 0.05, n)), 1.0)
    units = rng.integers(0, 40, n)
    return ew, fw, ec, fc, units, sub


class KeyedBootstrap(unittest.TestCase):
    def test_same_sample_same_interval_regardless_of_rng(self):
        ew, fw, ec, fc, u, sub = sample()
        a = es.double_ratio(ew, fw, ec, fc, np.random.default_rng(1), 400, u)
        b = es.double_ratio(ew, fw, ec, fc, np.random.default_rng(99), 400, u)
        self.assertEqual((a["lo"], a["hi"], a["gmean_lo"]), (b["lo"], b["hi"], b["gmean_lo"]))

    def test_single_group_combined_equals_double_ratio(self):
        ew, fw, ec, fc, u, sub = sample()
        d = es.double_ratio(ew, fw, ec, fc, None, 400, u, sub=sub)
        lr = np.log(ew / ec) - np.log(fw / fc)
        c = es.combined_median([(lr, u, sub)], None, 400)
        for k in ("ratio", "lo", "hi", "gmean", "gmean_lo", "gmean_hi", "p_sub", "cond_mean_ln", "cond_mean_ln_lo"):
            self.assertAlmostEqual(c[k], d[k], 12, k)


class MeanAndHurdle(unittest.TestCase):
    def test_zero_inflated_median_hides_mean(self):
        ew, fw, ec, fc, u, sub = sample(n=600, frac_zero=0.6, shift=0.08)
        d = es.double_ratio(ew, fw, ec, fc, None, 400, u, sub=sub)
        self.assertAlmostEqual(d["ratio"], 1.0, 12)                 # > 50 % exact ties at r = 1
        self.assertGreater(d["frac_tie"], 0.5)
        self.assertGreater(d["gmean"], 1.02)                         # the mean sees the subtracted pairs
        self.assertLess(d["gmean_lo"], d["gmean"]); self.assertGreater(d["gmean_hi"], d["gmean"])

    def test_hurdle_identity(self):
        ew, fw, ec, fc, u, sub = sample(n=500, frac_zero=0.3)
        d = es.double_ratio(ew, fw, ec, fc, None, 300, u, sub=sub)
        recon = d["p_sub"] * d["cond_mean_ln"] + (1 - d["p_sub"]) * d["mean_ln_nosub"]
        self.assertAlmostEqual(recon, d["mean_ln"], 12)
        self.assertAlmostEqual(d["cond_mean_ln"], 0.08, delta=0.02)
        self.assertLessEqual(d["p_sub_lo"], d["p_sub"]); self.assertGreaterEqual(d["p_sub_hi"], d["p_sub"])

    def test_cluster_tests_use_cluster_means(self):
        lr = np.r_[np.full(50, 0.1), np.full(50, -0.01)]
        u = np.r_[np.zeros(50, int), np.arange(1, 51)]
        t = es.cluster_tests(lr, u)
        self.assertEqual(t["n_clusters"], 51)
        # one positive cluster against 50 negative ones: the cluster sign test sees mostly negatives
        self.assertLess(t["cluster_sign_p"], 1e-10)

    def test_combined_seed_stats_linear(self):
        rng = np.random.default_rng(3)
        groups = [(rng.normal(m, 0.02, 80), rng.integers(0, 20, 80)) for m in (0.01, 0.02, 0.05)]
        c = es.combined_median(groups, None, 300)
        per = [math.exp(np.median(g[0])) for g in groups]
        self.assertAlmostEqual(c["mean_of_seeds_linear"], float(np.mean(per)), 12)
        self.assertAlmostEqual(c["seed_sd_linear"], float(np.std(per, ddof=1)), 12)
        self.assertEqual(c["bootstrap"], "hierarchical: seeds, then blocks within seed")


class Sphericity(unittest.TestCase):
    def test_sphere_and_needle(self):
        n = 32
        owner = np.full(n ** 3, -1)
        idx = np.arange(n ** 3)
        i, j, k = idx % n, (idx // n) % n, idx // (n * n)
        # object 0: a ball of radius 5 around (10,10,10); object 1: a 1-cell-thin line along x across the
        # periodic boundary (wraps), length 12
        ball = (i - 10) ** 2 + (j - 10) ** 2 + (k - 10) ** 2 <= 25
        line = (j == 25) & (k == 25) & ((i >= 26) | (i <= 5))
        owner[ball] = 0; owner[line] = 1
        s, cnt = ex.lagrangian_sphericity(owner, n, 2)
        self.assertGreater(s[0], 0.95)
        self.assertLess(s[1], 0.01)
        self.assertEqual(cnt[1], 12)

    def test_flat_sheet(self):
        n = 24
        owner = np.full(n ** 3, -1)
        idx = np.arange(n ** 3)
        i, j, k = idx % n, (idx // n) % n, idx // (n * n)
        owner[(k == 3) & (i < 10) & (j < 10)] = 0
        s, _ = ex.lagrangian_sphericity(owner, n, 1)
        self.assertLess(s[0], 1e-6)          # c/a = 0 for a single layer


class Bounds(unittest.TestCase):
    def test_manski(self):
        lr = np.log(np.linspace(0.9, 1.3, 101))
        lo, hi = ex.manski_median(lr, 0.0)
        self.assertAlmostEqual(lo, hi, 12)
        lo, hi = ex.manski_median(lr, 0.2)
        self.assertLess(lo, math.exp(np.median(lr))); self.assertGreater(hi, math.exp(np.median(lr)))
        self.assertEqual(ex.manski_median(lr, 0.6), (None, None))


class Regime(unittest.TestCase):
    def test_viel_inversion(self):
        # alpha(m = 1 keV, Omega_wdm = 0.25, h = 0.7) = 0.049 Mpc/h
        owdm, h = 0.25, 0.7
        alpha = 0.049 * 1.0 ** -1.11 * (owdm / 0.25) ** 0.11 * (h / 0.7) ** 1.22
        m = (alpha / (0.049 * (owdm / 0.25) ** 0.11 * (h / 0.7) ** 1.22)) ** (-1 / 1.11)
        self.assertAlmostEqual(m, 1.0, 12)

    def test_sigma_tophat_normalisation(self):
        k = np.exp(np.linspace(math.log(1e-4), math.log(1e3), 20000))
        pk = k ** 0.965 * (1 + (k / 0.1) ** 2) ** -2
        s8 = ex.sigma_tophat(8.0, k, pk)
        self.assertGreater(ex.sigma_tophat(2.0, k, pk), s8)   # sigma decreases with radius


if __name__ == "__main__":
    unittest.main()
