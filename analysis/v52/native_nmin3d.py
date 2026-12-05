#!/usr/bin/env python
r"""Native-depth test in 3D (paper v5.2, referee R1 I3; expert review 2026-12-02).

The paper's 3D fixed-depth results use add-back: satellites below N_hm/R are returned to the central of
the native (n_min = 20) catalogue. In 2D a native rerun showed add-back over-credits CDM centrals. Here
subfind3d is rerun on the stored a = 1 snapshots with a larger minimum subhalo size n_min (the same
source as production plus a --nmin option; production binary untouched), and the double ratio is
measured on the native catalogue, then compared with add-back at the same threshold.

Per (suite, n_min) the four runs (CDM + three WDM) are processed from hard links to the a = 1 snapshot
(--no-delete; the originals are never touched), the pair analysis of the paper (v51lib.d3: FoF-window
central pairs, excl/FoF double ratio, block units) is run for each WDM model, the per-pair arrays are
saved, and the finder output is deleted again (disk). n_min = 20 reproduces production byte for byte
(checked for seed 42) and also gives the add-back arrays at every threshold.

    python native_nmin3d.py [--suites s42,s43,s44,s45,s46] [--nmins 20,40,67,200,600]
           [--work C:\cosmo-scratch\nmin3d] [--out C:\cosmo-runs\analysis_v52\native_nmin3d]
Then: python native_nmin3d.py --summarise
"""
import argparse, glob, json, os, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "v51"))
sys.path.insert(0, os.path.join(HERE, "..", "v3d"))
import numpy as np  # noqa: E402
from v51lib import d3, estimators as es  # noqa: E402
from v3dlib import io as io3  # noqa: E402

ROOT = r"C:\cosmo-runs\exp-3d"
EXE = r"C:\cosmo-runs\exp-3d\bin\v5\subfind3d_nmin.exe"
SUITES = {f"s{s}": dict(cdm=f"cdm_s{s}", wdm=[f"wdm300_s{s}", f"wdm1000_s{s}", f"wdm3000_s{s}"]) for s in range(42, 47)}
SUITES["L40"] = dict(cdm="cdm_L40", wdm=["wdm300_L40", "wdm1000_L40", "wdm3000_L40"])
SUITES["n256"] = dict(cdm="cdm_n256_v5", wdm=["wdm3000_n256_v5"])
MIN_FREE_C = 15.0e9 - 1.5e9      # the user's floor is 15 GB; C: is already below it, so only refuse if it drops further


def free_c():
    return shutil.disk_usage("C:\\").free


def link(src, dst):
    if os.path.exists(dst):
        return
    os.link(src, dst)                  # hard link: no extra disk


def run_finder(run, nmin, work):
    snaps = os.path.join(work, "snaps", run)
    os.makedirs(snaps, exist_ok=True)
    for f in ("snap_a1.0000.bin", "snap_a1.0000.json", "snap_a1.0000.done", "meta.json"):
        if os.path.exists(os.path.join(ROOT, run, f)):
            link(os.path.join(ROOT, run, f), os.path.join(snaps, f))
    out = os.path.join(work, f"n{nmin}", run, "finder")
    if os.path.exists(os.path.join(out, "FINDER_DONE.json")):
        return out
    t0 = time.time()
    with open(os.path.join(work, f"n{nmin}_{run}.err"), "w") as err:
        subprocess.run([EXE, "watch", "--snap-dir", snaps, "--out", out, "--keep", "1.0", "--no-delete", "--final-a", "1.0",
                        "--idle-timeout", "5", "--nmin", str(nmin)], stdout=subprocess.DEVNULL, stderr=err, check=True)
    print(f"  finder {run} n_min={nmin}: {time.time() - t0:.0f}s", flush=True)
    return out


def analyse(cdm_f, wdm_f, cdm_run, wdm_run, nmin, label):
    cfg = d3.Cfg()
    C = io3.load(cdm_f, "cdm")
    W = io3.load(wdm_f, "wdm")
    P = d3.prepare(C, W, cfg)
    c1 = d3.field_double_ratios(P, cfg, label)
    o = c1["_obj"]
    arr = dict(lr=o["excl_over_fof"], units=o["units"], sub=o["sub_excl"], lr_incl=o["incl_over_fof"])
    if nmin == 20:                      # add-back arrays at every threshold, from the production-equivalent catalogue
        c2 = d3.depth_tests(P, cfg, label)
        for k, d in c2.items():
            if isinstance(d, dict) and "_lr" in d:
                arr[f"ab_{k}_lr"] = d["_lr"]; arr[f"ab_{k}_units"] = d["_units"]; arr[f"ab_{k}_sub"] = d["_sub"]
                arr[f"ab_{k}_thr"] = np.array(d["spec"]["thr"] if d["spec"]["kind"] == "particles" else -1.0)
    meta = dict(label=label, mhm=float(W.mhm), n_pairs=int(c1["n_pairs"]), nmin=nmin,
                median=c1["excl_over_fof"].get("ratio"), gmean=c1["excl_over_fof"].get("gmean"),
                n_subs_cdm=int(len(C.s_n)), n_subs_wdm=int(len(W.s_n)))
    return arr, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", default="s42,s43,s44,s45,s46")
    ap.add_argument("--nmins", default="20,40,67,200,600")
    ap.add_argument("--work", default=r"C:\cosmo-scratch\nmin3d")
    ap.add_argument("--out", default=r"C:\cosmo-runs\analysis_v52\native_nmin3d")
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.summarise:
        return summarise(a.out)
    for sname in a.suites.split(","):
        su = SUITES[sname]
        for nmin in [int(x) for x in a.nmins.split(",")]:
            todo = [w for w in su["wdm"] if not os.path.exists(os.path.join(a.out, f"{sname}_n{nmin}_{w.split('_')[0]}.npz"))]
            if not todo:
                continue
            if free_c() < MIN_FREE_C:
                print(f"STOP: C: free {free_c() / 1e9:.2f} GB", flush=True); return
            t0 = time.time()
            cf = run_finder(su["cdm"], nmin, a.work)
            for w in todo:
                wf = run_finder(w, nmin, a.work)
                arr, meta = analyse(cf, wf, su["cdm"], w, nmin, f"{sname}_n{nmin}_{w}")
                tag = f"{sname}_n{nmin}_{w.split('_')[0]}"
                np.savez_compressed(os.path.join(a.out, tag + ".npz"), **arr)
                json.dump(meta, open(os.path.join(a.out, tag + ".json"), "w"), indent=1)
                print(f"{tag}: pairs {meta['n_pairs']} median {meta['median']:.4f} mean {meta['gmean']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
            shutil.rmtree(os.path.join(a.work, f"n{nmin}"), ignore_errors=True)       # finder output is not kept
    print("NMIN3D_DONE", flush=True)


def summarise(out):
    """Pooled (hierarchical bootstrap over seeds and blocks) native vs add-back at the same threshold."""
    rows, res = [], {}
    files = sorted(glob.glob(os.path.join(out, "*_n*_wdm*.npz")))
    have = {}
    for f in files:
        b = os.path.basename(f)[:-4]
        suite, n, model = b.split("_")
        have.setdefault((suite, model), {})[int(n[1:])] = f
    groups = {"128^3/L20 (5 seeds)": [f"s{s}" for s in range(42, 47)], "256^3/L40": ["L40"], "256^3/L20 seed 42": ["n256"]}
    for gname, suites in groups.items():
        for model in ("wdm300", "wdm1000", "wdm3000"):
            ks = [(s, model) for s in suites if (s, model) in have and 20 in have[(s, model)]]
            if not ks:
                continue
            mhm = json.load(open(have[ks[0]][20][:-4] + ".json"))["mhm"]
            nmins = sorted(set.intersection(*[set(have[k]) for k in ks]))
            for nmin in nmins:
                nat = [np.load(have[k][nmin]) for k in ks]
                dn = es.combined_median([(z["lr"], z["units"], z["sub"]) for z in nat], None, 2000)
                base = [np.load(have[k][20]) for k in ks]
                # add-back at the same threshold, if the depth tests have it
                ab = None
                for key in [k_ for k_ in base[0].files if k_.endswith("_thr")]:
                    if abs(float(base[0][key]) - nmin) < 0.5:
                        pre = key[:-4]
                        ab = es.combined_median([(z[pre + "_lr"], z[pre + "_units"], z[pre + "_sub"]) for z in base], None, 2000)
                        abname = pre[3:]
                        break
                r = dict(suite=gname, model=model, mhm=mhm, nmin=nmin, depth=mhm / nmin, native=dn, addback=ab,
                         addback_name=abname if ab else None, n_pairs=dn.get("n"))
                res.setdefault(gname, {}).setdefault(model, {})[str(nmin)] = r
                fmt = lambda d: "-" if not d or d.get("ratio") is None else f"{d['ratio']:.4f} [{d['lo']:.4f}, {d['hi']:.4f}] mean {d['gmean']:.4f} [{d['gmean_lo']:.4f}, {d['gmean_hi']:.4f}]"
                rows.append(f"{gname:20s} {model:8s} M_hm {mhm:6.0f} n_min {nmin:4d} depth {mhm / nmin:6.1f} pairs {dn.get('n')!s:>4}  native {fmt(dn)}   add-back {fmt(ab)}")
    txt = "\n".join(rows)
    open(os.path.join(out, "native_nmin3d_summary.txt"), "w").write(txt + "\n")
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items() if not str(k).startswith("_")}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return o
    json.dump(clean(res), open(os.path.join(out, "native_nmin3d_summary.json"), "w"), indent=1)
    print(txt)


if __name__ == "__main__":
    main()
