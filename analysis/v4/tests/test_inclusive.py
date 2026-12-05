"""Inclusive-mass construction on a synthetic catalogue with a known answer, in memory and
through the CSV loader."""
import json, os, sys, tempfile, unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from v4lib import inclusive as inc
from v4lib import io

S = inc.ID_STRIDE
MP = 0.5   # particle mass of the synthetic run

# The story (masses in particles):
#   snapshot 0: A central of group 0 (100); B central of group 1 (40); C central of group 2 (10)
#   snapshot 1: A (120); B central of group 1 (50) with a new satellite D (5); C (12)
#   snapshot 2: B's group falls into A's: group 0 = A central (150) + B satellite (45) + D satellite (4); C (13)
#   snapshot 3: central/satellite SWAP in group 0: B labelled central (44), A labelled satellite (160);
#               D has merged into A (non-main progenitor); C (13)
# rows: (snapshot, index, host_id, is_central, mass, descendant (snapshot, index) or None, is_main_progenitor)
ROWS = [
    (0, 0, 0, 1, 100, (1, 0), 1),   # A
    (0, 1, 1, 1, 40, (1, 1), 1),    # B
    (0, 2, 2, 1, 10, (1, 3), 1),    # C
    (1, 0, 0, 1, 120, (2, 0), 1),   # A
    (1, 1, 1, 1, 50, (2, 1), 1),    # B
    (1, 2, 1, 0, 5, (2, 2), 1),     # D
    (1, 3, 2, 1, 12, (2, 3), 1),    # C
    (2, 0, 0, 1, 150, (3, 1), 1),   # A
    (2, 1, 0, 0, 45, (3, 0), 1),    # B
    (2, 2, 0, 0, 4, (3, 1), 0),     # D merges into A, not as its main progenitor
    (2, 3, 1, 1, 13, (3, 2), 1),    # C
    (3, 0, 0, 1, 44, None, 0),      # B (labelled central after the swap)
    (3, 1, 0, 0, 160, None, 0),     # A (labelled satellite)
    (3, 2, 1, 1, 13, None, 0),      # C
]
TIP = dict(A=3 * S + 1, B=3 * S + 0, C=3 * S + 2, D=2 * S + 2)
# expected: (m_peak_excl, m_peak_incl, first satellite snapshot)
#   A: exclusive peak 160; inclusive before its first satellite snapshot (3): max(100, 120, 150+45+4) = 199
#   B: exclusive peak 50; first satellite at snapshot 2; inclusive max(40, 50+5) = 55, NOT 44+160 from the swap
#   C: never a satellite, no substructure: 13 both
#   D: born a satellite: inclusive = exclusive = 5
EXPECT = dict(A=(160, 199, 3), B=(50, 55, 2), C=(13, 13, -1), D=(5, 5, 1))


def arrays():
    snap = np.array([r[0] for r in ROWS])
    full = np.array([r[0] * S + r[1] for r in ROWS])
    host = np.array([r[2] for r in ROWS])
    cen = np.array([r[3] for r in ROWS])
    mass = np.array([float(r[4]) for r in ROWS])
    desc = np.array([r[5][0] * S + r[5][1] if r[5] else -1 for r in ROWS])
    main = np.array([r[6] for r in ROWS])
    return snap, full, host, cen, mass, desc, main


class InMemory(unittest.TestCase):
    def test_branches(self):
        snap, full, host, cen, mass, desc, main = arrays()
        br = inc.branch_of_rows(full, desc, main)
        self.assertEqual(br[0], TIP["A"]); self.assertEqual(br[7], TIP["A"])
        self.assertEqual(br[1], TIP["B"]); self.assertEqual(br[8], TIP["B"])
        self.assertEqual(br[5], TIP["D"]); self.assertEqual(br[9], TIP["D"])     # D ends at snapshot 2
        self.assertEqual(br[2], TIP["C"])
        self.assertEqual(len(np.unique(br)), 4)

    def test_inclusive_rows(self):
        snap, full, host, cen, mass, desc, main = arrays()
        mi = inc.inclusive_rows(snap, host, cen, mass)
        self.assertEqual(mi[4], 55)      # B central at snapshot 1: 50 + 5
        self.assertEqual(mi[5], 5)       # satellite: own mass
        self.assertEqual(mi[7], 199)     # A central at snapshot 2: 150 + 45 + 4
        self.assertEqual(mi[11], 204)    # the swapped "central" at snapshot 3 carries the whole group

    def test_peaks_known_answer(self):
        snap, full, host, cen, mass, desc, main = arrays()
        br = inc.branch_of_rows(full, desc, main)
        pk = inc.branch_peaks(br, snap, cen, mass, inc.inclusive_rows(snap, host, cen, mass))
        for name, (pe, pi, fs) in EXPECT.items():
            i = int(np.where(pk["id"] == TIP[name])[0][0])
            self.assertEqual(pk["m_peak_excl"][i], pe, name)
            self.assertEqual(pk["m_peak_incl"][i], pi, name)
            self.assertEqual(pk["first_sat_snap"][i], fs, name)
        self.assertTrue(np.all(pk["m_peak_incl"] >= pk["m_peak_excl"]))
        self.assertFalse(pk["swap_suspect"].any())


class ThroughLoader(unittest.TestCase):
    """Write the synthetic catalogue in the on-disk format of the subhalo finder and load it."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.tmp.name
        s = os.path.join(d, "subhalos")
        os.makedirs(s)
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump(dict(particle_mass=MP, lattice=64, box=64.0, seed=1, dm=dict(model="wdm", M_hm_particles=30.0, k_hm=1.0, alpha=0.5, nu=1.12),
                           spectrum=dict(n=-1.5, R_c=0.1)), f)
        a_of = ["0.250", "0.500", "0.750", "1.000"]
        for k in range(4):
            with open(os.path.join(s, f"subhalos_a{a_of[k]}.csv"), "w") as f, open(os.path.join(s, f"subhalos_a{a_of[k]}_extra.csv"), "w") as g:
                f.write("id,host_id,is_central,n_bound,mass,x,y,vx,vy,vmax,rmax,sigma_v,r_half,a\n")
                g.write("id,x_com,y_com,x_most_bound,y_most_bound,most_bound_ids\n")
                for r in ROWS:
                    if r[0] == k:
                        i = k * S + r[1]
                        f.write(f"{i},{r[2]},{r[3]},{r[4]},{r[4] * MP:.6e},1.0,1.0,0,0,1,1,1,1,{a_of[k]}\n")
                        g.write(f"{i},1,1,1,1,{' '.join(str(1000 * (i % 997) + j) for j in range(20))}\n")
        with open(os.path.join(s, "tree.csv"), "w") as f:
            f.write("tree_id,snap_index,a,subhalo_id,desc_id,is_main_progenitor,mass,vmax\n")
            for r in ROWS:
                desc = r[5][0] * S + r[5][1] if r[5] else -1
                f.write(f"0,{r[0]},{a_of[r[0]]},{r[0] * S + r[1]},{desc},{r[6]},{r[4] * MP:.6e},1\n")
        with open(os.path.join(s, "hosts_a1.000.csv"), "w") as f:
            f.write("host_id,central_subhalo_id,m_fof,n_fof,m_central,vmax_central,x,y,R_host\n")
            f.write(f"0,{3 * S},{260 * MP},260,{44 * MP},1,1.0,1.0,2.0\n")
            f.write(f"1,{3 * S + 2},{20 * MP},20,{13 * MP},1,5.0,5.0,1.0\n")
            f.write(f"2,-1,{25 * MP},25,0,0,9.0,9.0,1.0\n")       # a group without a bound central
        with open(os.path.join(s, "branches_a1.000.csv"), "w") as f:
            f.write("branch_id,host_id_at_a1,status,mass_a1,vmax_a1,m_peak,v_peak,a_peak,a_infall,x,y,vx,vy,last_a\n")
            f.write(f"{TIP['A']},0,surviving,{160 * MP},1,{160 * MP},1,1.000,1.000,1.2,1.0,0,0,1.000\n")
            f.write(f"{TIP['B']},0,surviving,{44 * MP},1,{50 * MP},1,0.500,0.750,1.0,1.0,0,0,1.000\n")
            f.write(f"{TIP['C']},1,surviving,{13 * MP},1,{13 * MP},1,1.000,-1,5.0,5.0,0,0,1.000\n")
            f.write(f"{TIP['D']},0,disrupted,0,0,{5 * MP},1,0.500,0.500,1.0,1.0,0,0,0.750\n")

    def tearDown(self):
        self.tmp.cleanup()

    def test_load(self):
        M = io.load_model(self.tmp.name)
        self.assertEqual(M.mhm, 30.0)
        for name, (pe, pi, fs) in EXPECT.items():
            i = int(np.where(M.b_id == TIP[name])[0][0])
            self.assertAlmostEqual(M.b_mpeak[i], pe, places=6, msg=name)
            self.assertAlmostEqual(M.b_mpeak_tree[i], pe, places=6, msg=name)       # tree walk reproduces the catalogue M_peak
            self.assertAlmostEqual(M.b_mpeak_incl[i], pi, places=6, msg=name)
        # a = 1 group quantities: exclusive central, inclusive (central + satellites), FoF
        np.testing.assert_allclose(M.h_mcen, [44, 13, 0])
        np.testing.assert_allclose(M.h_incl, [204, 13, 0])
        np.testing.assert_allclose(M.h_nfof, [260, 20, 25])
        np.testing.assert_array_equal(M.h_nsub, [2, 1, 0])
        # tracers come from the snapshot in which each branch ends
        i = int(np.where(M.b_id == TIP["D"])[0][0])
        self.assertEqual(M.b_tr[i, 0], 1000 * (TIP["D"] % 997))
        self.assertTrue(io.is_complete(self.tmp.name, need_flags=False))
        self.assertFalse(io.is_complete(self.tmp.name, need_flags=True))             # no COMPLETE / PRUNED.txt

    def test_cache_roundtrip(self):
        with tempfile.TemporaryDirectory() as c:
            a = io.load_model(self.tmp.name, c)
            b = io.load_model(self.tmp.name, c)      # second call reads the .npz
            np.testing.assert_array_equal(a.b_mpeak_incl, b.b_mpeak_incl)
            np.testing.assert_array_equal(a.b_tr, b.b_tr)
            self.assertEqual(a.mhm, b.mhm)


if __name__ == "__main__":
    unittest.main()
