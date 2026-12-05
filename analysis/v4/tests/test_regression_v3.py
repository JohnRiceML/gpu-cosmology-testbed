"""Regression against numbers published in v3 / recorded by the referee panel, on the seed-1
catalogues.  Skipped when the run directories are not on this machine."""
import os, sys, unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from v4lib import core, io

EXP = os.environ.get("V4_TEST_EXP", r"D:\cosmo-runs\experiments\exp-corrected")
HAVE = all(os.path.isfile(os.path.join(EXP, m, "subhalos", "branches_a1.000.csv")) for m in ("cdm", "wdm_khm0.99"))


@unittest.skipUnless(HAVE, f"run directories not found under {EXP}")
class V3Numbers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cache = os.environ.get("V4_TEST_CACHE")
        cls.C = io.load_model(os.path.join(EXP, "cdm"), cache)
        cls.W = io.load_model(os.path.join(EXP, "wdm_khm0.99"), cache)
        cls.r = core.analyse_pair(cls.C, cls.W, core.Config(n_boot=200, do_fit=False))

    def test_tree_walk_reproduces_catalogue_mpeak(self):
        for M in (self.C, self.W):
            np.testing.assert_allclose(M.b_mpeak_tree, M.b_mpeak, rtol=1e-6)
            self.assertTrue(np.all(M.b_mpeak_incl >= M.b_mpeak * (1 - 1e-9)))

    def test_excess_window_top30(self):
        """panel_findings.md section K: 715 WDM vs 611 CDM subhaloes at 1.06-6.67 M_hm in the 28
        paired top-30 groups (ratio 1.170); 0.902 when recounted at the CDM partner's M_peak."""
        w = self.r["window"]["sub_top30"]
        self.assertEqual(self.r["samples"]["sub_top30"]["n_pairs"], 28)
        self.assertEqual((w["excl"]["n_wdm"], w["excl"]["n_cdm"]), (715.0, 611.0))
        self.assertAlmostEqual(w["excl_partner"]["ratio"], 0.902, delta=0.01)
        self.assertAlmostEqual(w["excl_hostnorm"]["ratio"], 1.081, delta=0.005)    # referee 4, mass-normalised

    def test_per_object_shift(self):
        """v3: median M_peak,WDM/M_peak,CDM = 1.064 +- 0.028 for matched pairs in the window."""
        v = self.r["per_object"]["sub_top30"]["excl"]["window"]
        self.assertAlmostEqual(v["median"], 1.064, delta=0.01)
        self.assertLess(abs(v["n"] - 467), 15)

    def test_fof_vs_central(self):
        """Referee 1: N(> 3000 m_p) WDM/CDM = 582/597 in FoF mass and 297/260 in central bound mass."""
        self.assertEqual((int((self.W.h_nfof > 3000).sum()), int((self.C.h_nfof > 3000).sum())), (582, 597))
        self.assertEqual((int((self.W.h_mcen > 3000).sum()), int((self.C.h_mcen > 3000).sum())), (297, 260))


if __name__ == "__main__":
    unittest.main()
