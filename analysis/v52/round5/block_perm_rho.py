"""Round 5, referee R4 item M4.1: block-permutation p-values for the tie-free and the partial Spearman
correlations of Section 6.7 (per-pair inside-r200c double ratios, our whole-subhalo estimator vs AHF).

The existing aperture_check.py computes a within-seed 4^3-block permutation p only for the full rho
(p_block_perm). Here the same clustering is respected for

  rho_no_tie       Spearman over pairs where not both ln r are exactly 0. The tie mask is recomputed on every
                   permuted sample (the statistic is applied to the permuted data); a "subset-first" variant
                   (drop joint ties once, then permute) is reported as a sensitivity check.
  rho_partial_lnM  partial rank correlation at fixed ln N_FoF(CDM), as in aperture_check.spearman_cluster.
                   Null by Freedman-Lane: the residual of rank(y) on rank(z) is permuted, so the y-z relation is
                   kept under the null; the naive variant (permute y itself) is reported as well.
  rho              the full correlation, for comparison with the existing p_block_perm.

Permutation schemes (two-sided p = 2 * min of the one-sided tail p-values, each (1 + #) / (N + 1); the
|T|-based p_abs is kept too, but it is misleading for rho_no_tie with a recomputed mask, whose null is centred
well below 0 because permuting y creates (0, y != 0) and (x != 0, 0) pairs):
  H  (primary, mirrors satellites_timing.perm_p_host): within each seed the y-vectors of whole 4^3 blocks are
     permuted among blocks that hold the same number of pairs. Pairs that share a block (including the few
     WDM objects matched to the same CDM halo) always move together. Blocks with a unique size in their seed
     stay fixed, which makes the test conservative.
  R  (mirrors aperture_check.spearman_cluster p_block_perm): all blocks within a seed are permuted; a block
     whose target has a different size draws its y values with replacement from the target block.
  P  (reference): within-seed pair-level permutation (ignores the blocks).
Pooled over M_hm: n-weighted mean of the per-M_hm statistics; the cluster is the physical 4^3 block (seed, u)
across all three M_hm, so a block's y-vectors at 300/1000/3000 move together (scheme H on the size signature
(n_300, n_1000, n_3000)); an independent-per-M_hm version is given for comparison.

Inputs  : C:\\cosmo-runs\\analysis_v52\\ahf_aperture\\pairs_{300,1000,3000}.npz (written by aperture_check.py)
Outputs : C:\\cosmo-runs\\analysis_v52\\round5\\block_perm_rho.json
Usage   : python block_perm_rho.py [--n-perm 20000] [--pairs-dir ...] [--out ...]
"""
import argparse, json, math, os, time
from collections import defaultdict
import numpy as np

BASE_SEED = 20261130
MHMS = ("300", "1000", "3000")
PAIRS = (("sf_r200c_whole", "ahf"), ("sf_r200c_cclip", "ahf"), ("sf_full", "ahf"))


def rank(x):
    o = np.argsort(x, kind="mergesort")
    xs = x[o]
    b = np.r_[True, xs[1:] != xs[:-1]]
    gid = np.cumsum(b) - 1
    first = np.flatnonzero(b)
    last = np.r_[first[1:], len(xs)] - 1
    r = np.empty(len(x))
    r[o] = 0.5 * (first + last)[gid]
    return r


def pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    d = math.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def rho(x, y):
    return pearson(rank(x), rank(y))


def resid(v, z):
    zc = z - z.mean()
    return v - v.mean() - zc * ((v - v.mean()) * zc).sum() / (zc * zc).sum()


class Cell:
    """One sample (x, y, z) with fixed precomputations."""

    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
        self.Rx, self.Rz, self.Ry = rank(x), rank(z), rank(y)
        self.ex = resid(self.Rx, self.Rz)
        self.fit = self.Ry - resid(self.Ry, self.Rz)       # fitted rank(y) on rank(z)
        self.ey = self.Ry - self.fit
        self.rxz = pearson(self.Rx, self.Rz)
        self.x0 = x == 0

    def stats(self, idx):
        """statistics with y replaced by y[idx] (idx may contain repeats under scheme R)"""
        yp = self.y[idx]
        out = {}
        Ryp = rank(yp)
        rxy = pearson(self.Rx, Ryp)
        out["rho"] = rxy
        k = ~(self.x0 & (yp == 0))
        out["rho_no_tie"] = rho(self.x[k], yp[k])
        out["n_no_tie"] = int(k.sum())
        ryz = pearson(Ryp, self.Rz)
        out["rho_partial_naive"] = (rxy - self.rxz * ryz) / math.sqrt(max((1 - self.rxz ** 2) * (1 - ryz ** 2), 1e-300))
        ystar = self.fit + self.ey[idx]
        out["rho_partial_lnM"] = pearson(self.ex, resid(ystar, self.Rz))
        return out


STATS = ("rho", "rho_no_tie", "rho_partial_lnM", "rho_partial_naive")


def build_classes(keys, sig_of):
    """keys: list of cluster keys (seed, ...) -> list of index arrays; sig_of(cluster) -> signature.
    Returns list of classes, each a list of index arrays of identical layout (k >= 2 clusters)."""
    cls = defaultdict(list)
    for ck, idx in keys.items():
        cls[(ck[0], sig_of(ck))].append(idx)
    classes = [np.array(v) for v in cls.values() if len(v) > 1]
    fixed = sum(len(v[0]) for v in cls.values() if len(v) == 1)
    log10_n = sum(math.lgamma(len(v) + 1) for v in cls.values()) / math.log(10)
    return classes, dict(n_clusters=len(keys), n_size_classes=len(cls), n_movable_classes=len(classes),
                         n_pairs_in_fixed_blocks=int(fixed), log10_distinct_block_relabellings=log10_n)


def perm_H(n, classes, rng):
    idx = np.arange(n)
    for c in classes:                                   # c: (k, s) int array
        idx[c.ravel()] = c[rng.permutation(len(c))].ravel()
    return idx


def perm_R(n, seed_blocks, rng):
    idx = np.arange(n)
    for bl in seed_blocks:                              # bl: list of index arrays (one seed)
        pi = rng.permutation(len(bl))
        for j, b in enumerate(bl):
            src = bl[pi[j]]
            idx[b] = src if len(src) == len(b) else src[rng.integers(0, len(src), len(b))]
    return idx


def perm_P(n, seed_groups, rng):
    idx = np.arange(n)
    for g in seed_groups:
        idx[g] = g[rng.permutation(len(g))]
    return idx


def run_null(n_perm, gen, statfun, obs):
    cnt = {k: 0 for k in obs}
    acc = {k: [] for k in obs}
    for _ in range(n_perm):
        s = statfun(gen())
        for k in obs:
            v = s[k]
            acc[k].append(v)
            cnt[k] += abs(v) >= abs(obs[k]) - 1e-12
    out = {}
    for k in obs:
        a = np.asarray(acc[k])
        hi = (1 + (a >= obs[k] - 1e-12).sum()) / (n_perm + 1)
        lo = (1 + (a <= obs[k] + 1e-12).sum()) / (n_perm + 1)
        out[k] = dict(p=float(min(1.0, 2 * min(hi, lo))), p_abs=(cnt[k] + 1) / (n_perm + 1), p_upper=float(hi),
                      null_mean=float(a.mean()), null_sd=float(a.std()),
                      z=float((obs[k] - a.mean()) / a.std()) if a.std() > 0 else None,
                      null_max_abs=float(np.abs(a).max()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-dir", default=r"C:\cosmo-runs\analysis_v52\ahf_aperture")
    ap.add_argument("--out", default=r"C:\cosmo-runs\analysis_v52\round5")
    ap.add_argument("--n-perm", type=int, default=20000)
    ap.add_argument("--n-perm-seed", type=int, default=10000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    D = {m: dict(np.load(os.path.join(a.pairs_dir, f"pairs_{m}.npz"))) for m in MHMS}
    res = dict(meta=dict(script="analysis/v52/round5/block_perm_rho.py", inputs=[os.path.join(a.pairs_dir, f"pairs_{m}.npz") for m in MHMS],
                         n_perm=a.n_perm, n_perm_per_seed=a.n_perm_seed, rng=f"numpy default_rng([{BASE_SEED}, key])",
                         p_definition="p (primary) = two-sided, 2 * min of the one-sided tails, each (1 + #) / (N + 1), capped at 1; "
                                      "needed because the recomputed-mask rho_no_tie null and the scheme-H nulls are not centred on 0. "
                                      "p_abs = (1 + #{|T*| >= |T0|}) / (N + 1); p_upper = one-sided (T* >= T0)",
                         schemes=dict(H="within seed, whole 4^3 blocks permuted among equal-size blocks (perm_p_host design)",
                                      R="within seed, all 4^3 blocks permuted, resampled to size (aperture_check p_block_perm design)",
                                      P="within seed, pair-level permutation (reference)"),
                         partial_null="Freedman-Lane (permute residual of rank y on rank lnM); naive = permute y"),
               per_mhm={}, pooled={})
    for xa, ya in PAIRS:
        pname = f"{xa}~{ya}"
        print(f"== {pname}", flush=True)
        res["per_mhm"][pname] = {}
        pooled_inputs = []
        for mi, m in enumerate(MHMS):
            d = D[m]
            x, y, z, sd, u = d[f"lr_{xa}"], d[f"lr_{ya}"], d["lnM_cdm"], d["seed"].astype(int), d["u"].astype(int)
            ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
            x, y, z, sd, u = x[ok], y[ok], z[ok], sd[ok], u[ok]
            n = len(x)
            cell = Cell(x, y, z)
            obs = cell.stats(np.arange(n))
            keys = {}
            for s_ in np.unique(sd):
                for b in np.unique(u[sd == s_]):
                    keys[(int(s_), int(b))] = np.where((sd == s_) & (u == b))[0]
            classes, info = build_classes(keys, lambda ck: len(keys[ck]))
            seed_blocks = [[keys[k] for k in keys if k[0] == s_] for s_ in np.unique(sd)]
            seed_groups = [np.where(sd == s_)[0] for s_ in np.unique(sd)]
            info["n_seeds"] = int(len(np.unique(sd))); info["n_pairs"] = int(n)
            info["blocks_per_seed"] = {int(s_): len(b) for s_, b in zip(np.unique(sd), seed_blocks)}
            ok_obs = {k: obs[k] for k in STATS}
            key = (mi + 1) * 100 + PAIRS.index((xa, ya))
            r = dict(n=n, n_no_tie=obs["n_no_tie"], observed=ok_obs, clusters=info)
            rng = np.random.default_rng([BASE_SEED, key, 1])
            r["H"] = run_null(a.n_perm, lambda: perm_H(n, classes, rng), cell.stats, ok_obs)
            rng = np.random.default_rng([BASE_SEED, key, 2])
            r["R"] = run_null(a.n_perm, lambda: perm_R(n, seed_blocks, rng), cell.stats, ok_obs)
            rng = np.random.default_rng([BASE_SEED, key, 3])
            r["P"] = run_null(a.n_perm, lambda: perm_P(n, seed_groups, rng), cell.stats, ok_obs)
            # subset-first no-tie (scheme H on the tie-free subset)
            k = ~((x == 0) & (y == 0))
            xs_, ys_, zs_, sds, us = x[k], y[k], z[k], sd[k], u[k]
            c2 = Cell(xs_, ys_, zs_)
            o2 = {"rho_no_tie": c2.stats(np.arange(len(xs_)))["rho"]}
            keys2 = {}
            for s_ in np.unique(sds):
                for b in np.unique(us[sds == s_]):
                    keys2[(int(s_), int(b))] = np.where((sds == s_) & (us == b))[0]
            cl2, inf2 = build_classes(keys2, lambda ck: len(keys2[ck]))
            rng = np.random.default_rng([BASE_SEED, key, 4])
            r["H_subset_first_no_tie"] = dict(run_null(a.n_perm, lambda: perm_H(len(xs_), cl2, rng),
                                                       lambda i: {"rho_no_tie": c2.stats(i)["rho"]}, o2)["rho_no_tie"], clusters=inf2)
            # per-seed scheme H
            ps = []
            for s_ in np.unique(sd):
                ks = sd == s_
                cs = Cell(x[ks], y[ks], z[ks])
                os_ = {k_: v for k_, v in cs.stats(np.arange(ks.sum())).items() if k_ in ("rho", "rho_no_tie", "rho_partial_lnM")}
                kk = {kb: np.where(u[ks] == kb[1])[0] for kb in keys if kb[0] == s_}
                cls_s, inf_s = build_classes(kk, lambda ck: len(kk[ck]))
                rng = np.random.default_rng([BASE_SEED, key, 10 + int(s_)])
                nn = run_null(a.n_perm_seed, lambda: perm_H(int(ks.sum()), cls_s, rng), cs.stats, os_)
                ps.append(dict(seed=int(s_), n=int(ks.sum()), observed=os_, p_H={k_: nn[k_]["p"] for k_ in os_},
                               n_blocks=inf_s["n_clusters"], log10_distinct=inf_s["log10_distinct_block_relabellings"],
                               n_pairs_in_fixed_blocks=inf_s["n_pairs_in_fixed_blocks"]))
            r["per_seed_H"] = ps
            res["per_mhm"][pname][m] = r
            pooled_inputs.append((m, x, y, z, sd, u))
            print(f"  M_hm {m}: n={n} rho={ok_obs['rho']:.3f} no_tie={ok_obs['rho_no_tie']:.3f} partial={ok_obs['rho_partial_lnM']:.3f} | "
                  f"p_H {r['H']['rho_no_tie']['p']:.2g}/{r['H']['rho_partial_lnM']['p']:.2g} z_H {r['H']['rho_no_tie']['z']:.1f}/{r['H']['rho_partial_lnM']['z']:.1f} "
                  f"| p_R {r['R']['rho_no_tie']['p']:.2g}/{r['R']['rho_partial_lnM']['p']:.2g} | blocks {info['n_clusters']} movable-classes {info['n_movable_classes']} "
                  f"fixed pairs {info['n_pairs_in_fixed_blocks']} log10 #perm {info['log10_distinct_block_relabellings']:.1f}  [{time.time() - t0:.0f}s]", flush=True)
        # pooled over M_hm
        offs = np.cumsum([0] + [len(p[1]) for p in pooled_inputs])
        N = offs[-1]
        cells = [Cell(p[1], p[2], p[3]) for p in pooled_inputs]
        slices = [np.arange(offs[i], offs[i + 1]) for i in range(len(MHMS))]

        def pstat(idx):
            per = [c.stats(idx[sl] - offs[i]) for i, (c, sl) in enumerate(zip(cells, slices))]
            ns = [len(sl) for sl in slices]; nt = [p["n_no_tie"] for p in per]
            out = {}
            for k_ in STATS:
                w = nt if k_ == "rho_no_tie" else ns
                out[k_] = float(sum(wi * p[k_] for wi, p in zip(w, per)) / sum(w))
            return out

        obs = pstat(np.arange(N))
        # joint clusters: (seed, u) across M_hm; signature = sizes at each M_hm
        joint = defaultdict(lambda: [[] for _ in MHMS])
        for i, (m, x, y, z, sd, u) in enumerate(pooled_inputs):
            for j in range(len(x)):
                joint[(int(sd[j]), int(u[j]))][i].append(offs[i] + j)
        jk = {ck: np.array([q for lst in v for q in lst]) for ck, v in joint.items()}
        sig = {ck: tuple(len(lst) for lst in v) for ck, v in joint.items()}
        cls_j, inf_j = build_classes(jk, lambda ck: sig[ck])
        indep = {}
        for i, (m, x, y, z, sd, u) in enumerate(pooled_inputs):
            for j in range(len(x)):
                indep.setdefault((int(sd[j]), m, int(u[j])), []).append(offs[i] + j)
        ik = {ck: np.array(v) for ck, v in indep.items()}
        cls_i, inf_i = build_classes(ik, lambda ck: (ck[1], len(ik[ck])))
        key = 900 + PAIRS.index((xa, ya))
        rng = np.random.default_rng([BASE_SEED, key, 1])
        pj = run_null(a.n_perm, lambda: perm_H(N, cls_j, rng), pstat, obs)
        rng = np.random.default_rng([BASE_SEED, key, 2])
        pi_ = run_null(a.n_perm, lambda: perm_H(N, cls_i, rng), pstat, obs)
        res["pooled"][pname] = dict(n=int(N), statistic="n-weighted mean over M_hm of the per-M_hm statistic (n_no_tie weights for rho_no_tie)",
                                    observed=obs, H_joint_across_mhm=pj, clusters_joint=inf_j, H_independent_per_mhm=pi_, clusters_independent=inf_i)
        print(f"  pooled: no_tie={obs['rho_no_tie']:.3f} partial={obs['rho_partial_lnM']:.3f} p_Hjoint {pj['rho_no_tie']['p']:.2g}/{pj['rho_partial_lnM']['p']:.2g} "
              f"z {pj['rho_no_tie']['z']:.1f}/{pj['rho_partial_lnM']['z']:.1f} | clusters {inf_j['n_clusters']} movable classes {inf_j['n_movable_classes']} "
              f"fixed pairs {inf_j['n_pairs_in_fixed_blocks']} log10 #perm {inf_j['log10_distinct_block_relabellings']:.1f} [{time.time() - t0:.0f}s]", flush=True)
    json.dump(res, open(os.path.join(a.out, "block_perm_rho.json"), "w"), indent=1)
    print("wrote", os.path.join(a.out, "block_perm_rho.json"))


if __name__ == "__main__":
    main()
