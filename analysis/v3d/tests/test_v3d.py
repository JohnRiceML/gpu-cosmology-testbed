"""Unit tests for analysis/v3d (python -m unittest discover -s analysis/v3d/tests -v)."""
import json, os, shutil, subprocess, sys, tempfile, unittest
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from v3dlib import match as mt, tf  # noqa: E402

EXE = os.environ.get("SUBFIND3D_EXE", r"D:\cargo-target\rustgames\release\subfind3d.exe")


class T(unittest.TestCase):
    def test_lattice_and_centroid_periodic(self):
        n, box = 8, 16.0
        # IDs of lattice cells (7, 0, 3) and (0, 0, 3): x-centroid across the periodic edge
        ids = np.array([[7 + n * (0 + n * 3), 0 + n * (0 + n * 3), -1]])
        c = mt.lag_centroid(ids, n, box)[0]
        self.assertTrue(abs(c[0] - 0.0) < 1e-6 or abs(c[0] - box) < 1e-6, c)
        self.assertAlmostEqual(c[1], 1.0, 6)
        self.assertAlmostEqual(c[2], 7.0, 6)

    def test_pair_groups_mutual_best(self):
        # 10 particles; A groups: {0..4}=0, {5..9}=1; B groups: {0..3}=1, {4..9}=0
        ga = np.array([0] * 5 + [1] * 5)
        gb = np.array([1] * 4 + [0] * 6)
        p, f = mt.pair_groups_by_particles(ga, gb, 2, 2)
        self.assertEqual(p.tolist(), [1, 0])
        self.assertAlmostEqual(f[0], 0.8)
        self.assertAlmostEqual(f[1], 1.0)
        # no mutual best: both A groups prefer B group 0
        p2, _ = mt.pair_groups_by_particles(np.array([0, 0, 1, 1, 1]), np.array([0, 0, 0, 0, 1]), 2, 2)
        self.assertEqual(int((p2 >= 0).sum()), 1)

    def test_match_shared_ids_then_lagrangian(self):
        tr_a = np.array([[1, 2, 3, -1], [100, 101, 102, 103]])
        tr_b = np.array([[3, 2, 9, 8], [500, 501, 502, 503], [1, 50, 60, 70]])
        p, meth, nsh = mt.match(tr_a, [100, 100], tr_b, [90, 100, 5000], [True, True, True], 16, 16.0)
        self.assertEqual(p[0], 0)
        self.assertEqual(meth[0], mt.METHOD_IDS)
        self.assertEqual(nsh[0], 2)

    def test_k_hm_definition(self):
        class M:
            n_side, box, mhm, omega_m, h = 128, 20.0, 1000.0, 0.3, 0.7
            spacing = 20.0 / 128
        k = tf.k_hm(M)
        nbar = M.n_side ** 3 / M.box ** 3
        self.assertAlmostEqual(4 * np.pi / 3 * nbar * (np.pi / k) ** 3, 1000.0, 6)
        t = (1 + (tf.alpha(M) * k) ** (2 * tf.NU)) ** (-5 / tf.NU)
        self.assertAlmostEqual(t, 0.5, 9)
        kp = tf.k_peak(M)
        self.assertTrue(0 < kp < k)

    @unittest.skipUnless(os.path.isfile(EXE), "subfind3d binary not built")
    def test_end_to_end_injected_shift(self):
        """Synthetic suite where every WDM object has 1.25x the particles: the analysis must
        recover 1.25 in every definition, and counts at the partner mass equal CDM counts."""
        d = tempfile.mkdtemp(prefix="v3d_e2e_")
        try:
            snaps, outr = os.path.join(d, "snaps"), os.path.join(d, "out")
            subprocess.run([EXE, "synth-suite", "--dir", os.path.join(snaps, "cdm"), "--seed", "5"], check=True, capture_output=True)
            subprocess.run([EXE, "synth-suite", "--dir", os.path.join(snaps, "wdm300"), "--seed", "5", "--mass-factor", "1.25", "--mhm", "300"],
                           check=True, capture_output=True)
            subprocess.run([EXE, "watch-root", "--root", snaps, "--out-root", outr, "--max-runs", "2", "--poll", "0.2", "--idle-timeout", "30"],
                           check=True, capture_output=True)
            subprocess.run([sys.executable, os.path.join(HERE, "..", "run_v3d.py"), "--root", outr, "--n-boot", "100", "--no-fit",
                            "--v4", os.path.join(d, "none.json")], check=True, capture_output=True)
            with open(os.path.join(outr, "analysis_3d", "results_3d.json")) as f:
                r = json.load(f)
            m = next(iter(r["suites"].values()))["models"]["300"]
            for d_ in ("fof", "m200c", "excl", "incl"):
                self.assertAlmostEqual(m["per_object"]["field"][d_]["window"]["median"], 1.25, delta=0.03, msg=d_)
            for d_ in ("excl", "excl_pre", "incl", "fof"):
                self.assertAlmostEqual(m["per_object"]["sub"][d_]["window"]["median"], 1.25, delta=0.04, msg=d_)
            for d_ in ("fof_partner", "excl_partner"):
                self.assertAlmostEqual(m["window"]["field"][d_]["ratio"], 1.0, delta=1e-9)
            self.assertAlmostEqual(m["window"]["sub"]["excl_partner"]["ratio"], 1.0, delta=1e-9)
            self.assertEqual(m["field_matching"]["agree_tracer_vs_particle_ge_complete"], 1.0)
        finally:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
