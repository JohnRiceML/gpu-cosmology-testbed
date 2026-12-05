"""Tracer matching, group pairing and the end-to-end pair analysis on synthetic models."""
import os, sys, unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from v4lib import matching as mt
from v4lib import core, io

LAT, BOX = 256, 256.0


def tracers_at(ix, iy, n=20, offset=0):
    """n lattice IDs in a compact patch around lattice site (ix, iy)."""
    out = []
    for j in range(n):
        out.append(((iy + (j + offset) // 5) % LAT) * LAT + (ix + (j + offset) % 5) % LAT)
    return np.array(out, np.int64)


class Match(unittest.TestCase):
    def setUp(self):
        # B: 0 and 1 surviving, 2 disrupted, 3 surviving far away, 4 surviving and massive
        self.tr_b = np.array([tracers_at(10, 10), tracers_at(100, 100), tracers_at(10, 10, offset=3), tracers_at(200, 40), tracers_at(150, 150)])
        self.m_b = np.array([500.0, 800.0, 300.0, 400.0, 5000.0])
        self.surv_b = np.array([True, True, False, True, True])

    def run_match(self, tr_a, m_a, **kw):
        return mt.match(np.atleast_2d(tr_a), np.atleast_1d(np.asarray(m_a, float)), self.tr_b, self.m_b, self.surv_b, LAT, BOX, **kw)

    def test_shared_ids(self):
        p, how, n = self.run_match(tracers_at(100, 100), 700.0)
        self.assertEqual((int(p[0]), int(how[0]), int(n[0])), (1, mt.METHOD_IDS, 20))

    def test_most_shared_wins(self):
        a = np.r_[self.tr_b[1][:14], self.tr_b[3][:6]]
        p, how, n = self.run_match(a, 700.0)
        self.assertEqual((int(p[0]), int(n[0])), (1, 14))

    def test_tie_broken_by_mass(self):
        a = np.r_[self.tr_b[1][:10], self.tr_b[4][:10]]
        p, how, n = self.run_match(a, 700.0)
        self.assertEqual(int(p[0]), 4)                      # 10 shared each; the more massive wins

    def test_surviving_preferred_over_disrupted(self):
        # B0 (surviving) and B2 (disrupted) overlap; an object sharing more IDs with the disrupted
        # one is still matched to the survivor if it shares at least MIN_SHARED with it
        a = self.tr_b[2].copy()
        self.assertGreaterEqual(len(np.intersect1d(a, self.tr_b[0])), mt.MIN_SHARED)
        p, how, n = self.run_match(a, 300.0)
        self.assertEqual(int(p[0]), 0)

    def test_disrupted_tier_used_when_no_survivor(self):
        tr_b = np.array([tracers_at(10, 10), tracers_at(60, 60)])
        p, how, n = mt.match(np.atleast_2d(tracers_at(60, 60)), np.array([100.0]), tr_b, np.array([100.0, 100.0]), np.array([True, False]), LAT, BOX)
        self.assertEqual((int(p[0]), int(how[0])), (1, mt.METHOD_IDS))

    def test_lagrangian_fallback(self):
        # no shared IDs, but the Lagrangian centroid is 5 sites from B3 (inside 0.5 R_L = 6) and the masses agree
        a = tracers_at(205, 40)
        self.assertEqual(len(np.intersect1d(a, self.tr_b[3])), 0)
        p, how, n = self.run_match(a, 450.0)
        self.assertEqual((int(p[0]), int(how[0]), int(n[0])), (3, mt.METHOD_LAGR, 0))
        # ... not if the masses differ by more than a factor 3
        p, how, n = self.run_match(a, 1500.0)
        self.assertEqual(int(p[0]), -1)
        # ... and not without the fallback
        p, how, n = self.run_match(a, 450.0, fallback=False)
        self.assertEqual(int(p[0]), -1)

    def test_unmatched(self):
        p, how, n = self.run_match(tracers_at(30, 220), 400.0)
        self.assertEqual((int(p[0]), int(how[0])), (-1, mt.METHOD_NONE))

    def test_single_shared_id_is_not_enough(self):
        a = tracers_at(30, 220)
        a[0] = self.tr_b[1][0]
        p, how, n = self.run_match(a, 400.0)
        self.assertEqual(int(p[0]), -1)

    def test_periodic_centroid(self):
        tr = np.array([[0, LAT - 1, LAT * (LAT - 1), LAT * LAT - 1]])     # the four corners of the box
        cx, cy = mt.lag_centroid(tr, LAT, BOX)
        self.assertTrue(min(cx[0], BOX - cx[0]) < 1.0 and min(cy[0], BOX - cy[0]) < 1.0)


def synthetic_pair(shift=1.2, drop_every=0, seed=3, n_groups=120):
    """A 'CDM' model of n_groups groups, each a central plus four satellites, and a 'WDM' model
    made of the same objects (same tracers, positions and FoF masses) whose exclusive and inclusive
    subhalo masses are multiplied by `shift`.  drop_every = k removes every k-th satellite from the
    WDM model.  Known answers: per-object ratio = shift; the partner-mass recount of the WDM
    objects equals the CDM counts exactly."""
    rng = np.random.default_rng(seed)
    S = io.ID_STRIDE

    def build(scale, drop):
        h_id, h_c, h_n, h_m, h_x, h_y, h_R, h_incl, h_nsub = [], [], [], [], [], [], [], [], []
        b = {k: [] for k in ("id", "host", "surv", "ma1", "mpeak", "vpeak", "apeak", "ainf", "x", "y", "lasta", "incl", "tr")}
        nid = 0
        r2 = np.random.default_rng(seed)
        for g in range(n_groups):
            ix, iy = int(r2.integers(0, LAT)), int(r2.integers(0, LAT))
            nf = float(np.round(10 ** r2.uniform(3.2, 4.5)))
            mc = 0.5 * nf
            sats = [nf * f for f in (0.08, 0.04, 0.03, 0.02)]
            keep = [not (drop and (g + j) % drop == 0) for j in range(4)]
            cid = 15 * S + nid
            objs = [(cid, mc * scale, 0, 0, -1.0, True)] + [(15 * S + nid + 1 + j, sats[j] * scale, 7 * (j + 1), 9 * (j + 1), 0.5, keep[j]) for j in range(4)]
            nid += 5
            incl = 0.0
            for (i, m, ox, oy, ainf, kp) in objs:
                if not kp:
                    continue
                incl += m
                b["id"].append(i); b["host"].append(g); b["surv"].append(True); b["ma1"].append(m); b["mpeak"].append(m)
                b["vpeak"].append(m ** 0.5); b["apeak"].append(1.0); b["ainf"].append(ainf)
                b["x"].append((ix + 0.1 * ox / 9.0) % BOX); b["y"].append((iy + 0.1 * oy / 9.0) % BOX); b["lasta"].append(1.0)
                b["incl"].append(m); b["tr"].append(tracers_at((ix + ox) % LAT, (iy + oy) % LAT))
            h_id.append(g); h_c.append(cid); h_n.append(nf); h_m.append(mc * scale); h_x.append(float(ix)); h_y.append(float(iy)); h_R.append(3.0)
            h_incl.append(incl); h_nsub.append(sum(keep) + 1)
        d = dict(dir="synthetic", name="synthetic", mp=1.0, lattice=LAT, box=BOX, seed=1, mhm=None, k_hm=None, t_alpha=None, t_nu=None, spec_n=-1.5, spec_rc=0.1,
                 variant=None, n_snap=16,
                 h_id=np.array(h_id), h_central=np.array(h_c), h_nfof=np.array(h_n), h_mcen=np.array(h_m), h_x=np.array(h_x), h_y=np.array(h_y), h_R=np.array(h_R),
                 h_incl=np.array(h_incl), h_nsub=np.array(h_nsub),
                 b_id=np.array(b["id"]), b_host=np.array(b["host"]), b_surv=np.array(b["surv"]), b_ma1=np.array(b["ma1"]), b_mpeak=np.array(b["mpeak"]),
                 b_vpeak=np.array(b["vpeak"]), b_apeak=np.array(b["apeak"]), b_ainf=np.array(b["ainf"]), b_x=np.array(b["x"]), b_y=np.array(b["y"]),
                 b_lasta=np.array(b["lasta"]), b_mpeak_incl=np.array(b["incl"]), b_tr=np.array(b["tr"]))
        return io.Model(d)

    C = build(1.0, 0)
    W = build(shift, drop_every)
    W.mhm, W.k_hm, W.t_alpha, W.t_nu = 300.0, 1.0, 0.45, 1.12
    return C, W


class EndToEnd(unittest.TestCase):
    def test_known_shift_and_recount(self):
        C, W = synthetic_pair(shift=1.2)
        cfg = core.Config(n_boot=50, n_boot_fit=0, do_fit=False, npatch=4)
        r = core.analyse_pair(C, W, cfg)
        self.assertEqual(r["pairing"]["n_paired"], len(C.h_id))                # every group paired ...
        hc, hw, _ = core.pair_hosts(C, W, cfg)
        np.testing.assert_array_equal(C.h_id[hc], W.h_id[hw])                  # ... with itself
        self.assertAlmostEqual(r["sub_matching"]["frac_matched"], 1.0)
        self.assertAlmostEqual(r["sub_matching"]["frac_partner_counted_sat"], 1.0)
        # per-object ratios: exactly the imposed shift for subhaloes and field centrals, 1 for FoF mass
        for grp, d, want in (("sub", "excl", 1.2), ("sub", "incl", 1.2), ("field", "excl", 1.2), ("field", "fof", 1.0)):
            self.assertAlmostEqual(r["per_object"][grp][d]["above_complete"]["median"], want, places=9, msg=(grp, d))
        # counted at the partner's mass the WDM population is the CDM population, bin by bin
        for s, d in (("sub_all", "excl_partner"), ("sub_all", "incl_partner"), ("field", "excl_partner"), ("field", "fof")):
            c = r["curves"][s][d]
            self.assertEqual(c["n_cdm"], c["n_wdm"], (s, d))
            self.assertGreater(sum(c["n_cdm"]), 100)
        # ... while in their own (shifted) mass the counts differ
        c = r["curves"]["sub_all"]["excl"]
        self.assertNotEqual(c["n_cdm"], c["n_wdm"])
        m_lo = min(c["x_lo"]) * W.mhm                                         # first bin edge above completeness
        sat_w, _ = core.counted_sats(W)
        self.assertEqual(sum(c["n_wdm"]), int((W.b_mpeak[sat_w] >= m_lo).sum()))
        self.assertGreater(sum(c["n_wdm"]), sum(c["n_cdm"]))                  # heavier objects cross the mass cut: an apparent excess
        # satellites: 4 per group, the central is not counted
        self.assertEqual(r["sub_matching"]["n_cdm_sats"], 4 * len(C.h_id))

    def test_dropped_objects_are_a_suppression(self):
        C, W = synthetic_pair(shift=1.0, drop_every=4)
        r = core.analyse_pair(C, W, core.Config(n_boot=50, n_boot_fit=0, do_fit=False, npatch=4))
        c = r["curves"]["sub_all"]["excl"]
        m_lo = min(c["x_lo"]) * W.mhm
        sat_c, _ = core.counted_sats(C)
        sat_w, _ = core.counted_sats(W)
        want = (W.b_mpeak[sat_w] >= m_lo).sum() / (C.b_mpeak[sat_c] >= m_lo).sum()
        self.assertEqual(int(sat_w.sum()), 3 * len(C.h_id))                    # one of four satellites removed per group
        self.assertTrue(0.6 < want < 0.9)
        self.assertAlmostEqual(sum(c["n_wdm"]) / sum(c["n_cdm"]), want, places=9)
        c2 = r["curves"]["sub_all"]["excl_partner"]                            # no mass shift: the recount changes nothing
        self.assertEqual(c2["n_wdm"], c["n_wdm"])
        self.assertAlmostEqual(r["per_object"]["sub"]["excl"]["above_complete"]["median"], 1.0, places=9)

    def test_seed_reproducibility(self):
        C, W = synthetic_pair(shift=1.1, drop_every=5)
        a = core.analyse_pair(C, W, core.Config(n_boot=40, do_fit=False, npatch=4, seed=11))
        b = core.analyse_pair(C, W, core.Config(n_boot=40, do_fit=False, npatch=4, seed=11))
        c = core.analyse_pair(C, W, core.Config(n_boot=40, do_fit=False, npatch=4, seed=12))
        self.assertEqual(a["curves"]["sub_all"]["excl"]["err"], b["curves"]["sub_all"]["excl"]["err"])
        self.assertNotEqual(a["curves"]["sub_all"]["excl"]["err"], c["curves"]["sub_all"]["excl"]["err"])
        self.assertEqual(a["curves"]["sub_all"]["excl"]["ratio"], c["curves"]["sub_all"]["excl"]["ratio"])   # point estimates do not depend on the seed

    def test_counted_satellite_definition(self):
        C, _ = synthetic_pair()
        sat, hrow = core.counted_sats(C)
        self.assertEqual(int(sat.sum()), 4 * len(C.h_id))
        self.assertFalse(sat[C.b_ainf < 0].any())            # centrals (a_infall = -1) are never counted
        C.b_x = C.b_x + np.where(C.b_ainf > 0, 10.0, 0.0)    # move the satellites outside R_host = 3
        self.assertEqual(int(core.counted_sats(C)[0].sum()), 0)


if __name__ == "__main__":
    unittest.main()
