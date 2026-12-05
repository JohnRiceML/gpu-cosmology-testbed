"""Quantile estimator, bootstrap, parametric form, chi-square, upturn finder."""
import math, os, sys, unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from v4lib import stats as st
from v4lib import core
from v4lib import experiment as ex


def grid(dex=0.15, lo=-1.5, hi=1.5):
    e = 10.0 ** np.arange(lo, hi + 1e-9, dex)
    return e, np.sqrt(e[:-1] * e[1:])


class Pava(unittest.TestCase):
    def test_known_answer(self):
        np.testing.assert_allclose(st.pava([1, 3, 2, 4], [1, 1, 1, 1]), [1, 2.5, 2.5, 4])
        np.testing.assert_allclose(st.pava([3, 1], [3, 1]), [2.5, 2.5])          # weighted mean
        np.testing.assert_allclose(st.pava([5, 4, 3, 2, 1], [1] * 5), [3] * 5)   # fully pooled

    def test_properties(self):
        rng = np.random.default_rng(1)
        for _ in range(50):
            y, w = rng.normal(size=30), rng.uniform(0.1, 5, size=30)
            f = st.pava(y, w)
            self.assertTrue(np.all(np.diff(f) >= -1e-12))
            self.assertAlmostEqual(float((f * w).sum()), float((y * w).sum()), places=9)   # preserves the weighted sum
        y = np.sort(rng.normal(size=20))
        np.testing.assert_allclose(st.pava(y, np.ones(20)), y)   # monotone input unchanged


class Quantiles(unittest.TestCase):
    def test_crossing_statuses(self):
        lx = np.log([1.0, 2.0, 4.0])
        v, s = st.crossing(lx, np.array([0.1, 0.3, 0.7]), 0.5)
        self.assertEqual(s, "ok")
        self.assertAlmostEqual(math.exp(v), 2.0 * 2 ** 0.5, places=12)   # halfway in ln x between 2 and 4
        self.assertEqual(st.crossing(lx, np.array([0.6, 0.7, 0.8]), 0.5)[1], "below")
        self.assertEqual(st.crossing(lx, np.array([0.1, 0.2, 0.3]), 0.5)[1], "above")

    def test_recovers_known_curve(self):
        """Noise-free counts drawn from a known suppression: M20, M50, M80 within the binning error."""
        e, xc = grid(0.15, -2, 2)
        for m50, s, beta in ((0.4, 0.9, 3.0), (1.5, 1.0, 1.0), (0.37, 0.4, 2.6)):
            nc = 1e6 * xc ** -0.84
            nw = nc * st.supp(xc, m50, s, beta)
            q, status = st.quantiles_from_counts(xc, nc, nw)
            for lev, got in zip(st.LEVELS, q):
                true = st.supp_quantile(m50, s, beta, lev)
                if e[0] * 1.5 < true < e[-1] / 1.5:
                    self.assertLess(abs(math.log(got / true)), 0.03, (m50, s, beta, lev, got, true))

    def test_overshoot_and_low_mass_upturn(self):
        """A ratio that overshoots 1 and a non-monotone first bin do not break the estimator."""
        e, xc = grid(0.15, -1, 1.5)
        nc = 1e5 * xc ** -0.84
        f = st.supp(xc, 0.4, 0.9, 6.0) * (1 + 0.15 * (xc > 1))
        f[0] = f[2]                      # spurious upturn in the lowest bin
        q, status = st.quantiles_from_counts(xc, nc, nc * f)
        self.assertEqual(status[1], "ok")
        self.assertLess(abs(math.log(q[1] / 0.4)), 0.05)

    def test_host_normalisation(self):
        e, xc = grid()
        nc = 1e5 * xc ** -0.84
        nw = 1.2 * nc * st.supp(xc, 0.5, 1.0, 2.0)
        q1, _ = st.quantiles_from_counts(xc, nc, nw, norm=1.2)
        q0, _ = st.quantiles_from_counts(xc, nc, nc * st.supp(xc, 0.5, 1.0, 2.0))
        np.testing.assert_allclose(q1, q0, rtol=1e-9)

    def test_bootstrap_interval_and_seed(self):
        """Pair bootstrap over units: reproducible for a seed, different for another, and the
        interval covers the truth for Poisson units."""
        e, xc = grid(0.15, -1.2, 1.2)
        rng = np.random.default_rng(5)
        n_units = 200
        mu_c = 40.0 * xc ** -0.84
        C = rng.poisson(mu_c, size=(n_units, len(xc))).astype(float)
        W = rng.poisson(mu_c * st.supp(xc, 0.4, 0.9, 3.0), size=(n_units, len(xc))).astype(float)
        w1 = st.boot_weights(st.rng_for(7, "hosts"), n_units, 300)
        w2 = st.boot_weights(st.rng_for(7, "hosts"), n_units, 300)
        w3 = st.boot_weights(st.rng_for(8, "hosts"), n_units, 300)
        np.testing.assert_array_equal(w1, w2)
        self.assertFalse(np.array_equal(w1, w3))
        np.testing.assert_allclose(w1.sum(1), n_units)
        q, qb = st.boot_quantiles(xc, C, W, w1)
        m = q[0.5]
        self.assertEqual(m["status"], "ok")
        # the target is the estimator applied to the noise-free expectation (the log-linear
        # interpolation between 0.15-dex bin centres has its own small bias, tested above)
        target = st.quantiles_from_counts(xc, mu_c, mu_c * st.supp(xc, 0.4, 0.9, 3.0))[0][1]
        self.assertLess(abs(target / 0.4 - 1), 0.04)
        self.assertTrue(m["lo95"] < target < m["hi95"], (m, target))
        self.assertLess(m["hi"] - m["lo"], 0.1)
        self.assertEqual(qb.shape, (300, 3))

    def test_boot_ratio(self):
        C = np.array([[10.0, 0.0], [30.0, 0.0]])
        W = np.array([[5.0, 0.0], [15.0, 0.0]])
        r, e, rb = st.boot_ratio(C, W, st.boot_weights(st.rng_for(1, "x"), 2, 50))
        self.assertAlmostEqual(r[0], 0.5)
        self.assertTrue(np.isnan(r[1]))
        self.assertAlmostEqual(e[0], 0.0)     # every unit has the same ratio -> no bootstrap scatter


class Parametric(unittest.TestCase):
    def test_form(self):
        for m50, s, beta in ((0.4, 0.9, 3.0), (2.0, 1.0, 1.0), (0.3, 2.0, 50.0)):
            self.assertAlmostEqual(float(st.supp(m50, m50, s, beta)), 0.5, places=10)
            for lev in (0.2, 0.8):
                self.assertAlmostEqual(float(st.supp(st.supp_quantile(m50, s, beta, lev), m50, s, beta)), lev, places=9)
            x = 1e-4 * m50
            slope = math.log(float(st.supp(2 * x, m50, s, beta)) / float(st.supp(x, m50, s, beta))) / math.log(2)
            self.assertAlmostEqual(slope, s, places=2)      # low-mass slope is s = beta*|gamma|

    def test_matches_alpha_beta_gamma(self):
        # the classic (alpha, beta, gamma) = (2.7, 1.0, -0.99) of Lovell et al. 2014
        a, b, g = 2.7, 1.0, -0.99
        m50 = a / (0.5 ** (1 / g) - 1) ** (1 / b)
        x = np.logspace(-2, 2, 9)
        np.testing.assert_allclose(st.supp(x, m50, -b * g, b), (1 + (a / x) ** b) ** g, rtol=1e-10)

    def test_fit_recovers(self):
        e, xc = grid(0.15, -1.5, 1.5)
        nc = np.round(3e4 * xc ** -0.84)
        D0 = st.FitData(e[:-1], e[1:], nc, nc)
        nw = nc * D0.fbin(0.4, 0.9, 3.0)          # expected counts with the same in-bin weighting
        m50, s, beta, _ = st.fit_supp(st.FitData(e[:-1], e[1:], nc, nw))
        self.assertLess(abs(m50 / 0.4 - 1), 0.01)
        self.assertLess(abs(s / 0.9 - 1), 0.03)
        self.assertLess(abs(beta / 3.0 - 1), 0.1)


class Chi2(unittest.TestCase):
    def test_sf(self):
        self.assertAlmostEqual(st.chi2_sf(3.841458820694124, 1), 0.05, places=6)
        self.assertAlmostEqual(st.chi2_sf(18.307038053275146, 10), 0.05, places=6)
        self.assertAlmostEqual(st.chi2_sf(2.0, 2), math.exp(-1.0), places=10)
        self.assertAlmostEqual(st.chi2_sf(0.0, 5), 1.0)
        self.assertLess(st.chi2_sf(200.0, 10), 1e-30)


class Upturn(unittest.TestCase):
    def test_minimum_located(self):
        lm = np.log(20.0) + 0.1 * math.log(10) * (np.arange(25) + 0.5)
        m = np.exp(lm)
        y = 1e4 * ((m / 130.0) ** -1.5 + (m / 130.0) ** 0.9)      # analytic minimum at 130 * (1.5/0.9)^(1/2.4)
        true = 130.0 * (1.5 / 0.9) ** (1 / 2.4)
        v, s = core.find_upturn(lm, y)
        self.assertEqual(s, "ok")
        self.assertLess(abs(math.log(math.exp(v) / true)), 0.08)

    def test_no_minimum(self):
        lm = np.linspace(3, 8, 20)
        self.assertEqual(core.find_upturn(lm, np.exp(-0.8 * lm))[1], "none")           # monotonically falling
        self.assertEqual(core.find_upturn(lm, np.exp(+0.8 * lm))[1], "below_range")    # rising from the first bin


class Universality(unittest.TestCase):
    def _models(self, shift):
        cfg = core.Config()
        e = core.xgrid(cfg)
        xc = np.sqrt(e[:-1] * e[1:])
        out = {}
        for mhm, sh in ((300.0, 1.0), (1000.0, shift)):
            k = (e[:-1] * mhm >= 160) & (xc < 50)
            r = st.supp(xc[k] / sh, 0.4, 0.9, 3.0)
            out[ex.key_of(mhm)] = dict(curves={"field": {"fof": dict(x=xc[k].tolist(), ratio=r.tolist(), err=[0.02] * int(k.sum()), n_cdm=[100.0] * int(k.sum()))}})
        return out, cfg

    def test_identical_curves_collapse(self):
        m, cfg = self._models(1.0)
        u = ex.universality(m, cfg)["field"]["fof"]["x_le_10"]
        self.assertGreater(u["total_dof"], 3)
        self.assertAlmostEqual(u["total_chi2"], 0.0, places=12)
        self.assertAlmostEqual(u["total_p"], 1.0, places=9)

    def test_shifted_curves_fail(self):
        m, cfg = self._models(1.5)
        u = ex.universality(m, cfg)["field"]["fof"]["x_le_10"]
        self.assertLess(u["total_p"], 1e-6)
        self.assertGreater(u["collapse_chi2"], 30)


if __name__ == "__main__":
    unittest.main()
