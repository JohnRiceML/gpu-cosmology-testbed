#!/usr/bin/env python
r"""Independent-finder cross-check of the 3D excl/FoF result with AHF (Knollmann & Knebe 2009).

AHF is run on the same a = 1 snapshots as subfind3d. Each AHF top-level halo is assigned to the
subfind3d FoF group holding the majority of its particles, so AHF masses are compared on exactly
the FoF-window central pairs of the paper (d3.prepare + d3.window_mask, same bootstrap units).

Per paired group, in particles:
  ahf_m200c   AHF M_halo (RhoVir = 0, Dvir = 200: M200c, bound, inclusive) / m_p
  ahf_incl    AHF npart of the central host (bound, inclusive of its subhaloes)
  ahf_excl_T  host particles not in any direct AHF subhalo with npart >= T (T = 20 is AHF native;
              T = M_hm / R for the fixed-depth tests, as in the paper's C2)

Estimators (es.double_ratio, WDM/CDM per object):
  ahf_excl/fof       compare with subfind excl/fof on the SAME pairs (both are reported)
  ahf_m200c/fof      compare with subfind m200c/fof
  ahf_excl/ahf_incl  a FoF-free statistic: needs no subfind3d quantity at all
  depth tests        ahf_excl_T/ahf_incl (FoF-free, used in the paper) and ahf_excl_T/fof (reference only)
Pooled values use the hierarchical seed-and-block bootstrap (estimators.combined_median) since round 3
(2026-11-30); the v5.2 flat seed x patch bootstrap is superseded.

    python ahf_crosscheck.py reduce   AHF_PREFIX OUT.npz          (AHF_halos + AHF_particles -> npz)
    python ahf_crosscheck.py synth    FINDER_DIR OUT.npz          (subfind3d itself in AHF form: validation)
    python ahf_crosscheck.py compare  --ahf DIR --root3d DIR --out DIR

The 'synth' file reproduces subfind3d's own exclusive masses through this code path, so
'compare' on synth files must give exactly the paper's C1/C2 excl/FoF numbers (pipeline check).
"""
import argparse, glob, json, math, os, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "v51"))
sys.path.insert(0, os.path.join(HERE, "..", "v3d"))
import numpy as np  # noqa: E402
from v51lib import d3, estimators as es  # noqa: E402
from v51lib.d2 import threshold_specs  # noqa: E402
from v3dlib import io as io3  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- AHF -> npz
def read_ahf_halos(path):
    with open(path) as f:
        head = f.readline().lstrip("#").split()
    names = [h.split("(")[0] for h in head]
    tab = np.loadtxt(path, comments="#", ndmin=2)
    col = {n: tab[:, i] for i, n in enumerate(names) if i < tab.shape[1]}
    return col


def read_ahf_particles(path):
    """[(haloID, ids)] in file order. Handles files with or without the leading halo count."""
    with open(path) as f:
        first = f.readline().split()
        txt = f.read()
    tok = np.array(txt.split(), dtype=np.int64)
    if len(first) == 2:                     # no count line: first line is a halo header
        tok = np.concatenate([np.array(first, np.int64), tok])
    out, p = [], 0
    while p < len(tok):
        n, hid = int(tok[p]), int(tok[p + 1])
        p += 2
        out.append((hid, tok[p:p + 2 * n:2].copy()))
        p += 2 * n
    if len(first) == 1:
        assert len(out) == int(first[0]), (len(out), first)
    return out


def save_npz(out, hid, host, npart, mhalo, pos, lists):
    ptr = np.zeros(len(lists) + 1, np.int64)
    ptr[1:] = np.cumsum([len(x) for x in lists])
    ids = np.concatenate(lists).astype(np.uint32) if lists else np.zeros(0, np.uint32)
    np.savez_compressed(out, hid=np.asarray(hid, np.int64), host=np.asarray(host, np.int64), npart=np.asarray(npart, np.int64),
                        mhalo=np.asarray(mhalo, float), pos=np.asarray(pos, float), ptr=ptr, ids=ids)


def cmd_reduce(prefix, out):
    hp = sorted(glob.glob(prefix + "*AHF_halos"))
    pp = sorted(glob.glob(prefix + "*AHF_particles"))
    assert len(hp) == 1 and len(pp) == 1, (hp, pp)
    H = read_ahf_halos(hp[0])
    P = read_ahf_particles(pp[0])
    hid = H["ID"].astype(np.int64)
    assert len(P) == len(hid), (len(P), len(hid))
    pid = np.array([h for h, _ in P], np.int64)
    assert np.array_equal(pid, hid), "AHF_particles and AHF_halos order differ"
    lists = [x for _, x in P]
    npart = H["npart"].astype(np.int64)
    assert np.array_equal(npart, [len(x) for x in lists])
    pos = np.stack([H["Xc"], H["Yc"], H["Zc"]], 1) / 1000.0      # kpc/h -> Mpc/h
    save_npz(out, hid, H["hostHalo"].astype(np.int64), npart, H["Mhalo"], pos, lists)
    log(f"{out}: {len(hid)} haloes, {int((~np.isin(H['hostHalo'].astype(np.int64), hid)).sum())} top-level")


def cmd_synth(finder, out):
    """subfind3d in AHF form: host = all bound particles of the group's subhaloes (inclusive),
    direct subhaloes = the satellites (exclusive sets). host - satellites = central excl."""
    M = io3.load(finder)
    sub_of, grp_of = M.maps()
    ids = np.arange(len(sub_of))
    bound = sub_of >= 0
    o = np.argsort(grp_of[bound], kind="stable")
    gids, gstart = np.unique(grp_of[bound][o], return_index=True)
    gend = np.r_[gstart[1:], o.size]
    gid_ids = ids[bound][o]
    so = np.argsort(sub_of[bound], kind="stable")
    sids, sstart = np.unique(sub_of[bound][so], return_index=True)
    send = np.r_[sstart[1:], so.size]
    sid_ids = ids[bound][so]
    hid, host, npart, mhalo, pos, lists = [], [], [], [], [], []
    for k, g in enumerate(gids):
        lst = gid_ids[gstart[k]:gend[k]]
        hid.append(int(g) + 1); host.append(0); npart.append(len(lst)); mhalo.append(M.h_m200c[g] * M.mp); pos.append(M.h_pos[g]); lists.append(lst)
    for k, s in enumerate(sids):
        if M.s_cen[s]:
            continue
        lst = sid_ids[sstart[k]:send[k]]
        hid.append(10_000_000 + int(s)); host.append(int(M.s_gid[s]) + 1); npart.append(len(lst)); mhalo.append(len(lst) * M.mp); pos.append(M.s_pos[s]); lists.append(lst)
    save_npz(out, hid, host, npart, mhalo, pos, lists)
    log(f"{out}: synthetic, {len(gids)} hosts")


# ----------------------------------------------------------------------------- per-group AHF masses
class AHF:
    def __init__(self, path):
        z = np.load(path)
        self.__dict__.update({k: z[k] for k in z.files})
        self.n = len(self.hid)
        self.row = {int(h): i for i, h in enumerate(self.hid)}
        self.top = np.array([int(h) not in self.row for h in self.host])
        self.kids = {}
        for i, h in enumerate(self.host):
            if int(h) in self.row:
                self.kids.setdefault(self.row[int(h)], []).append(i)

    def members(self, i):
        return self.ids[self.ptr[i]:self.ptr[i + 1]].astype(np.int64)


def group_quantities(A, M, thresholds, min_frac=0.5):
    """Per subfind3d group g: AHF central row and masses (NaN when no AHF central)."""
    _, grp_of = M.maps()
    ng = len(M.h_nfof)
    cen = np.full(ng, -1, np.int64)
    best = np.zeros(ng)
    frac_of = np.full(ng, np.nan)
    for i in np.where(A.top)[0]:
        g = grp_of[A.members(i)]
        g = g[g >= 0]
        if g.size == 0:
            continue
        vals, cnt = np.unique(g, return_counts=True)
        j = np.argmax(cnt)
        frac = cnt[j] / A.npart[i]
        if frac < min_frac:
            continue
        gg = vals[j]
        if A.npart[i] > best[gg]:
            best[gg], cen[gg], frac_of[gg] = A.npart[i], i, frac
    q = dict(row=cen, maj_frac=frac_of, m200c=np.full(ng, np.nan), incl=np.full(ng, np.nan))
    for t in thresholds:
        q[f"excl_{t:g}"] = np.full(ng, np.nan)
    mark = np.zeros(len(grp_of) + 1, np.int32)
    for g in np.where(cen >= 0)[0]:
        i = cen[g]
        mem = A.members(i)
        q["m200c"][g] = A.mhalo[i] / M.mp
        q["incl"][g] = A.npart[i]
        kids = A.kids.get(i, [])
        for t in thresholds:
            keep = [k for k in kids if A.npart[k] >= t]
            if keep:
                sid = np.concatenate([A.members(k) for k in keep])
                mark[sid] = 1
                q[f"excl_{t:g}"][g] = float((mark[mem] == 0).sum())
                mark[sid] = 0
            else:
                q[f"excl_{t:g}"][g] = float(len(mem))
    return q


# ----------------------------------------------------------------------------- compare
def runs_3d(root):
    out = {}
    for name, f in io3.discover(root).items():
        if not re.search(r"_s\d+$", name):          # v5 seed suite only (v4 dirs share seed 42)
            continue
        m = json.load(open(sorted(glob.glob(os.path.join(f, "catalogs", "cat_a*.json")))[-1], encoding="utf-8"))
        if int(m["n_side"]) != 128 or abs(float(m["box"]) - 20) > 1e-6:
            continue
        out.setdefault(int(m["seed"]), []).append((name, f, float(m["M_hm_particles"] or 0)))
    return out


def summarise(d):
    if d.get("ratio") is None:
        return d.get("status", "n/a")
    return f"{d['ratio']:.4f} [{d['lo']:.4f}, {d['hi']:.4f}] n={d['n']}"


def cmd_compare(a):
    cfg = d3.Cfg()
    os.makedirs(a.out, exist_ok=True)
    res, pooled = {}, {}
    for seed, runs in sorted(runs_3d(a.root3d).items()):
        cdm = [r for r in runs if r[2] == 0]
        if len(cdm) != 1:
            continue
        cname, cf, _ = cdm[0]
        ca = os.path.join(a.ahf, cname + ".npz")
        if not os.path.isfile(ca):
            log(f"skip seed {seed}: no {ca}")
            continue
        C = io3.load(cf, cname)
        AC = AHF(ca)
        for wname, wf, mhm in sorted((r for r in runs if r[2] > 0), key=lambda r: r[2]):
            wa = os.path.join(a.ahf, wname + ".npz")
            if not os.path.isfile(wa):
                log(f"skip {wname}: no {wa}")
                continue
            W = io3.load(wf, wname)
            AW = AHF(wa)
            P = d3.prepare(C, W, cfg)
            thr = sorted({20.0} | {sp["thr"] for _, sp in threshold_specs(mhm) if sp["kind"] == "particles" and sp["thr"] >= 20.0})
            qc, qw = group_quantities(AC, C, thr), group_quantities(AW, W, thr)
            iw, ic = P["iw"], P["ic"]
            k = d3.window_mask(W.h_nfof[iw], C.h_nfof[ic], mhm, cfg)
            a_, b_ = iw[k], ic[k]
            have = (qw["row"][a_] >= 0) & (qc["row"][b_] >= 0)
            a_, b_ = a_[have], b_[have]
            u = P["patch_c"][b_]
            rng = None
            label = f"ahf|seed{seed}|{mhm:g}"
            r = dict(run_wdm=wname, M_hm=mhm, n_window_pairs=int(k.sum()), n_with_ahf_central_both=int(have.sum()),
                     ahf_maj_frac_median=dict(cdm=float(np.nanmedian(qc["maj_frac"][b_])), wdm=float(np.nanmedian(qw["maj_frac"][a_]))))
            DR = lambda nw, dw, nc, dc: es.double_ratio(nw, dw, nc, dc, rng, cfg.n_boot, u)
            r["subfind_excl_over_fof"] = DR(W.h_excl[a_], W.h_nfof[a_], C.h_excl[b_], C.h_nfof[b_])
            r["ahf_excl_over_fof"] = DR(qw["excl_20"][a_], W.h_nfof[a_], qc["excl_20"][b_], C.h_nfof[b_])
            r["subfind_m200c_over_fof"] = DR(W.h_m200c[a_], W.h_nfof[a_], C.h_m200c[b_], C.h_nfof[b_])
            r["ahf_m200c_over_fof"] = DR(qw["m200c"][a_], W.h_nfof[a_], qc["m200c"][b_], C.h_nfof[b_])
            r["subfind_excl_over_incl"] = DR(W.h_excl[a_], W.h_incl[a_], C.h_excl[b_], C.h_incl[b_])
            r["ahf_excl_over_ahf_incl"] = DR(qw["excl_20"][a_], qw["incl"][a_], qc["excl_20"][b_], qc["incl"][b_])
            r["ahf_shift_excl"] = es.shift(qw["excl_20"][a_], qc["excl_20"][b_], rng, cfg.n_boot, u)
            r["subfind_shift_excl"] = es.shift(W.h_excl[a_], C.h_excl[b_], rng, cfg.n_boot, u)
            dep = {}
            for name, sp in threshold_specs(mhm):
                if sp["kind"] != "particles" or sp["thr"] < 20.0:
                    continue
                dep[name] = DR(qw[f"excl_{sp['thr']:g}"][a_], W.h_nfof[a_], qc[f"excl_{sp['thr']:g}"][b_], C.h_nfof[b_])
                dep[name]["thr"] = sp["thr"]
            r["ahf_depth_excl_over_fof"] = dep   # excl_T / FoF (FoF denominator: kept for reference, NOT the paper's depth test)
            # round 3: FoF-free depth test (excl_T / AHF incl), the per-seed version of aperture_check.py's ahf|depth_*
            dep2 = {}
            for name, sp in threshold_specs(mhm):
                if sp["kind"] != "particles" or sp["thr"] < 20.0:
                    continue
                dep2[name] = DR(qw[f"excl_{sp['thr']:g}"][a_], qw["incl"][a_], qc[f"excl_{sp['thr']:g}"][b_], qc["incl"][b_])
                dep2[name]["thr"] = sp["thr"]
            r["ahf_depth_excl_over_incl"] = dep2
            with np.errstate(divide="ignore", invalid="ignore"):
                lr_s = np.log(W.h_excl[a_] / C.h_excl[b_]) - np.log(W.h_nfof[a_] / C.h_nfof[b_])
                lr_a = np.log(qw["excl_20"][a_] / qc["excl_20"][b_]) - np.log(W.h_nfof[a_] / C.h_nfof[b_])
                lr_f = np.log(qw["excl_20"][a_] / qc["excl_20"][b_]) - np.log(qw["incl"][a_] / qc["incl"][b_])
                ok = np.isfinite(lr_s) & np.isfinite(lr_a)
                # NB: lr_s and lr_a share the FoF denominator, so this correlation is partly mechanical. The FoF-free
                # (excl/incl) correlations used in the paper are computed in aperture_check.py.
                r["spearman_excl_over_fof_shared_denominator"] = d3.spearman(lr_s[ok], lr_a[ok]) if ok.sum() > 5 else None
            res.setdefault(str(seed), {})[f"{mhm:g}"] = r
            pl = pooled.setdefault(f"{mhm:g}", dict(s=[], a=[], f=[], u=[]))
            pl["s"].append(lr_s); pl["a"].append(lr_a); pl["f"].append(lr_f); pl["u"].append(u)
            log(f"seed {seed} M_hm {mhm:g}: pairs {int(have.sum())}/{int(k.sum())}  subfind excl/fof {summarise(r['subfind_excl_over_fof'])}"
                f"  AHF excl/fof {summarise(r['ahf_excl_over_fof'])}  AHF excl/incl {summarise(r['ahf_excl_over_ahf_incl'])}")
    # pooled over seeds (round 3): hierarchical seed-and-block bootstrap, estimators.combined_median (the
    # estimator of Tables 6 and 8). The v5.2 flat (seed*1000 + patch) block bootstrap is no longer computed.
    pool = {}
    for m, pl in pooled.items():
        cm = lambda key: es.combined_median(list(zip(pl[key], pl["u"])), None, cfg.n_boot)
        pool[m] = dict(subfind_excl_over_fof=cm("s"), ahf_excl_over_fof=cm("a"), ahf_excl_over_ahf_incl=cm("f"))
    out = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), ahf_dir=os.path.abspath(a.ahf), per_seed=res, pooled=pool,
               notes=dict(pooled="hierarchical bootstrap: seeds, then 4^3 blocks within seed (estimators.combined_median); replaces the "
                                 "v5.2 flat seed x patch bootstrap (superseded 2026-11-30, round 3)",
                          per_seed="single-seed block+object bootstrap (estimators.double_ratio), unchanged",
                          ahf_depth_excl_over_fof="FoF-denominator depth test, kept for reference only; the paper's depth test is "
                                                  "FoF-free: ahf_depth_excl_over_incl here (per seed) and aperture_check.json ahf|depth_* (pooled)",
                          spearman_excl_over_fof_shared_denominator="shares the FoF denominator (partly mechanical); not used in the paper; "
                                                                     "see aperture_check.json spearman_cluster"))
    with open(os.path.join(a.out, "ahf_crosscheck.json"), "w") as f:
        json.dump(jsonable(out), f, indent=1)
    lines = ["AHF cross-check, pooled over the five 128^3 seeds: median double ratio WDM/CDM [16-84%] and mean exp<ln r> [16-84%]",
             "from the HIERARCHICAL bootstrap (seeds, then 4^3 blocks within seed; estimators.combined_median, as Tables 6 and 8).",
             "excl/fof rows use the FoF denominator (AHF's excl/fof is dominated by the r200c profile effect, Section 6.7);",
             "the FoF-free comparison and the depth tests are in aperture_check.txt.", ""]
    for m in sorted(pool, key=float):
        lines.append(f"M_hm = {m}")
        for k, v in pool[m].items():
            g = f"{v['gmean']:.4f} [{v['gmean_lo']:.4f}, {v['gmean_hi']:.4f}]" if v.get("ratio") else "n/a"
            lines.append(f"  {k:28s} median {summarise(v)}  mean exp<ln r> {g}")
    open(os.path.join(a.out, "ahf_crosscheck.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("reduce"); r.add_argument("prefix"); r.add_argument("out")
    s = sp.add_parser("synth"); s.add_argument("finder"); s.add_argument("out")
    c = sp.add_parser("compare"); c.add_argument("--ahf", required=True); c.add_argument("--root3d", default=r"C:\cosmo-runs\exp-3d"); c.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "reduce":
        cmd_reduce(a.prefix, a.out)
    elif a.cmd == "synth":
        cmd_synth(a.finder, a.out)
    else:
        cmd_compare(a)


if __name__ == "__main__":
    main()
