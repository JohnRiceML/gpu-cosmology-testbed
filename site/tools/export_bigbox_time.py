"""Export time-resolved 384^3 / L40 (seed 42) data for the site: halo assembly time-lapse, finder-depth
explorer, merger trees, and power spectra. Visualisation only; reads the finder catalogs, trees and P(k) CSVs.

Writes site/assets/bb/:
  tl384.json + tl384_<model>.bin   subhaloes with n_bound >= NMIN_TL at every snapshot, linked to descendants
      per row (12 bytes): u16 x,y,z (pos / box * 65536); u8 m = (log10 n_bound - 2) / 4 * 255;
      u8 flags (bit0 central, bit1 merges into its central next, bit2 has descendant); u32 desc row in next snapshot
  depth384.json   for the six close-up pairs: CDM and WDM FoF group, central and satellites (positions relative to
                  the CDM central), and the pipeline's own post-hoc threshold double ratios for that pair
  tree384.json    merger tree of the most massive matched pair's central, CDM and WDM
  pk384.json      P(k) at every output for CDM and the three WDM models

usage: python site/tools/export_bigbox_time.py
"""
import csv, glob, json, os, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "assets", "bb")
RUN = r"D:\cosmo-runs-384\{}_n384_L40"
PIPE = r"C:\cosmo-runs\analysis_v52\n384_L40"
BOX = 40.0
NMIN_TL = 100
ID = 100_000_000


def snaps(model):
    rows = list(csv.DictReader(open(os.path.join(RUN.format(model), "finder", "snapshots.csv"))))
    return [float(r["a"]) for r in rows]


def subs(model, a):
    f = os.path.join(RUN.format(model), "finder", "catalogs", f"subs_a{a:.4f}.csv")
    d = np.loadtxt(f, delimiter=",", skiprows=1, usecols=(0, 1, 2, 3, 4, 5, 6))
    return d.reshape(-1, 7)  # sid gid is_central n_bound x y z


def groups(model, a):
    f = os.path.join(RUN.format(model), "finder", "catalogs", f"groups_a{a:.4f}.csv")
    return np.loadtxt(f, delimiter=",", skiprows=1).reshape(-1, 13)


def tree(model):
    """desc[(snap, sid)] = (dsnap, dsid, kind); also root id."""
    desc, root = {}, {}
    with open(os.path.join(RUN.format(model), "finder", "tree.csv")) as f:
        r = csv.reader(f); next(r)
        for sub_id, snap, sid, desc_id, kind, main, branch, troot in r:
            s, i = int(snap), int(sid)
            root[(s, i)] = int(troot)
            if kind in ("direct", "into_central", "skip"):
                d = int(desc_id)
                desc[(s, i)] = (d // ID, d % ID, kind, int(main))
    return desc, root


def timelapse(model, A, desc):
    rows, meta = [], []
    keep_idx = []
    cats = [subs(model, a) for a in A]
    for s, c in enumerate(cats):
        k = np.nonzero(c[:, 3] >= NMIN_TL)[0]
        keep_idx.append({int(c[j, 0]): n for n, j in enumerate(k)})
    for s, c in enumerate(cats):
        k = np.nonzero(c[:, 3] >= NMIN_TL)[0]
        n = len(k)
        arr = np.zeros(n, dtype=[("x", "<u2"), ("y", "<u2"), ("z", "<u2"), ("m", "u1"), ("f", "u1"), ("d", "<u4")])
        p = (c[k, 4:7] % BOX) / BOX * 65536
        arr["x"], arr["y"], arr["z"] = [np.minimum(np.round(p[:, j]), 65535) for j in range(3)]
        arr["m"] = np.clip(np.round((np.log10(c[k, 3]) - 2) / 4 * 255), 0, 255)
        fl = (c[k, 2] > 0).astype(np.uint8)
        dd = np.full(n, 0xFFFFFFFF, np.uint32)
        for r_, j in enumerate(k):
            t = desc.get((s, int(c[j, 0])))
            if t and t[0] == s + 1 and s + 1 < len(cats):
                tgt = keep_idx[s + 1].get(t[1])
                if tgt is not None:
                    dd[r_] = tgt; fl[r_] |= 4
                    if t[2] == "into_central": fl[r_] |= 2
        arr["f"], arr["d"] = fl, dd
        rows.append(arr.tobytes()); meta.append(n)
    with open(os.path.join(OUT, f"tl384_{model}.bin"), "wb") as f:
        for b in rows: f.write(b)
    return meta


def depth(A, cut_meta):
    out = []
    a1 = len(A) - 1
    sc, gc = subs("cdm", A[a1]), groups("cdm", A[a1])
    sw, gw = subs("wdm3000", A[a1]), groups("wdm3000", A[a1])
    h = np.load(os.path.join(PIPE, "halos_wdm3000_n384L40.npz"))
    pz = np.load(os.path.join(PIPE, "pair_wdm3000_n384L40.npz"))
    assert np.allclose(pz["fdr_excl_over_fof"], h["lr_excl_over_fof"], rtol=1e-6), "pair/halo order differs"
    for c in cut_meta:
        i = c["pair"]
        cen = np.array(c["pos"])
        rec = dict(k=c["k"], pair=i, label=c["label"], ratio=c["ratio"])
        for tag, S, G, gid in (("cdm", sc, gc, int(h["c_gid"][i])), ("wdm", sw, gw, int(h["w_gid"][i]))):
            g = G[G[:, 0] == gid][0]
            m = S[S[:, 1] == gid]
            assert int(g[1]) == int(h[("c_" if tag == "cdm" else "w_") + "fof"][i]), (tag, i)
            d = (m[:, 4:7] - cen + BOX / 2) % BOX - BOX / 2
            cent = m[m[:, 2] > 0]
            sats = m[m[:, 2] == 0]
            ds = (sats[:, 4:7] - cen + BOX / 2) % BOX - BOX / 2
            rec[tag] = dict(n_fof=int(g[1]), excl=int(g[4]), incl=int(g[5]), r200c=round(float(g[7]), 4),
                            central=[round(float(v), 4) for v in ((cent[0, 4:7] - cen + BOX / 2) % BOX - BOX / 2)],
                            sats=[[round(float(x), 4), round(float(y), 4), round(float(z), 4), int(n)] for (x, y, z), n in zip(ds, sats[:, 3])])
        rec["pipeline_posthoc"] = {k[9:-3]: round(float(np.exp(pz[k][i])), 4) for k in pz.files if k.startswith("dep_nthr_") and k.endswith("_lr")}
        rec["pipeline_native20"] = round(float(np.exp(pz["dep_native_nmin20_lr"][i])), 4)
        # reproduce the post-hoc threshold rule (satellites below n_thr are added back to the central) as a check
        def r_at(nt):
            v = []
            for tag in ("wdm", "cdm"):
                t = rec[tag]; add = sum(s[3] for s in t["sats"] if s[3] < nt)
                v.append((t["excl"] + add) / t["n_fof"])
            return v[0] / v[1]
        rec["check_simple_rule"] = {str(nt): round(r_at(nt), 4) for nt in (20, 50, 100, 200, 500)}
        out.append(rec)
    return out


def tree_of(model, A, desc, root, sid_final):
    rid = root[(len(A) - 1, sid_final)]
    nodes = [k for k, v in root.items() if v == rid]
    cats = {}
    idx = {k: n for n, k in enumerate(sorted(nodes))}
    snap, nb, dsc, main = [], [], [], []
    for k in sorted(nodes):
        s, i = k
        if s not in cats:
            c = subs(model, A[s]); cats[s] = dict(zip(c[:, 0].astype(int), c[:, 3].astype(int)))
        snap.append(int(s)); nb.append(int(cats[s].get(i, 0)))
        t = desc.get(k)
        dsc.append(idx.get((t[0], t[1]), -1) if t else -1); main.append(t[3] if t else 0)
    return dict(n=len(snap), snap=snap, n_bound=nb, desc=dsc, main=main, root=idx[(len(A) - 1, sid_final)])


def pk():
    out = {}
    for m in ("cdm", "wdm3000", "wdm1000", "wdm300"):
        files = sorted(glob.glob(os.path.join(RUN.format(m), "pk_a*.csv")), key=lambda f: float(re.search(r"a([\d.]+)\.csv", f).group(1)))
        rows = []
        for f in files:
            a = float(re.search(r"a([\d.]+)\.csv", f).group(1))
            d = np.loadtxt(f, delimiter=",", skiprows=1)
            rows.append(dict(a=a, p=[float(f"{v:.5g}") for v in d[:, 1]], lin=[float(f"{v:.5g}") for v in d[:, 3]]))
        out[m] = dict(k=[float(f"{v:.5g}") for v in d[:, 0]], shot=float(d[0, 2]), snaps=rows)
    return out


def main():
    bb = json.load(open(os.path.join(OUT, "bigbox.json")))
    A = snaps("cdm")
    assert A == snaps("wdm3000")
    meta = dict(source="384^3/L40 seed 42 finder catalogs (subs_a*.csv, tree.csv)", box=BOX, a=A, nmin=NMIN_TL,
                row_bytes=12, mp_msun_h=bb["mp_msun_h"], counts={})
    trees = {}
    h = np.load(os.path.join(PIPE, "halos_wdm3000_n384L40.npz"))
    i0 = bb["cuts"][0]["pair"]
    for m in ("cdm", "wdm3000"):
        print("model", m, flush=True)
        desc, root = tree(m)
        meta["counts"][m] = timelapse(m, A, desc)
        g = groups(m, A[-1]); gid = int(h["c_gid" if m == "cdm" else "w_gid"][i0])
        sid = int(g[g[:, 0] == gid][0][2])
        trees[m] = tree_of(m, A, desc, root, sid)
        print(m, "tl rows", sum(meta["counts"][m]), "tree nodes", trees[m]["n"], flush=True)
    json.dump(meta, open(os.path.join(OUT, "tl384.json"), "w"), separators=(",", ":"))
    json.dump(dict(a=A, pair=i0, label=bb["cuts"][0]["label"], **trees), open(os.path.join(OUT, "tree384.json"), "w"), separators=(",", ":"))
    dp = depth(A, bb["cuts"])
    json.dump(dict(a=1.0, box=BOX, cut_width=bb["cut"]["width"], mp_msun_h=bb["mp_msun_h"], pairs=dp,
                   rule="post-hoc threshold: satellites with n_bound < n_thr are added back to the central's exclusive mass"),
              open(os.path.join(OUT, "depth384.json"), "w"), separators=(",", ":"))
    for r in dp:
        print(r["label"], "pipeline", r["pipeline_native20"], r["pipeline_posthoc"], "simple", r["check_simple_rule"])
    json.dump(pk(), open(os.path.join(OUT, "pk384.json"), "w"), separators=(",", ":"))
    for f in sorted(os.listdir(OUT)):
        if f.startswith(("tl384", "depth384", "tree384", "pk384")): print(f, os.path.getsize(os.path.join(OUT, f)))


if __name__ == "__main__":
    main()
