#!/usr/bin/env python
r"""Data for the site's "big run" section (#bigrun, js/bigrun.js): the 256^3/L20 five-seed suite,
plus the 384^3/L40 big-box run (n384 block and the ladder's r384 points).

Reads whatever the pipeline (analysis/v52/pipeline_n256_seeds.py) has finished under
C:\cosmo-runs\analysis_v52\n256_seeds and writes site/assets/bigrun_v52.json. Rerun it after each seed:

    python site/tools/make_bigrun_json.py

Sources
  256^3 per seed : pair_<model>_s<S>.{json,npz}, halos_<model>_s<S>.npz (seed 42: smoke_s42/, the paper's run)
  256^3 pooled   : recomputed here cumulatively in pipeline order with estimators.combined_median
                   (hierarchical bootstrap), the same estimator as the pipeline's n256_seeds_v52.json
  128^3 reference: analysis_v52/native_nmin3d/native_nmin3d_summary.json (n_min 20 = production, 5 seeds)
                   analysis_v52/expert_tests/t1_aperture_profile.json (common-aperture profile, 5 seeds)
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "analysis", "v51"))
from v51lib import estimators as es  # noqa: E402

SRC = r"C:\cosmo-runs\analysis_v52\n256_seeds"
SRC384 = r"C:\cosmo-runs\analysis_v52\n384_L40"   # 384^3/L40 single-seed run (seed 42, box 8x the volume)
NMIN = r"C:\cosmo-runs\analysis_v52\native_nmin3d\native_nmin3d_summary.json"
AP128 = r"C:\cosmo-runs\analysis_v52\expert_tests\t1_aperture_profile.json"
OUT = os.path.join(REPO, "site", "assets", "bigrun_v52.json")
ORDER = [42, 44, 45, 43, 46]          # the order the seeds arrive (42 is the paper's existing run)
FS = ["0.5", "1", "1.5", "2"]
MODELS = {"wdm3000": 3000, "wdm300": 300}
# native finder rerun at depth N_hm / n_min = 15: n_min at 256^3 and the matching 128^3 n_min
D15 = {"wdm3000": (1600, "200"), "wdm300": (160, "20")}
STEPS = {"sim_cdm": "CDM simulation", "prune_cdm": "tidying CDM files", "sim_w3000": "WDM 3000 simulation",
         "prune_w3000": "tidying WDM 3000 files", "ana_w3000": "WDM 3000 analyses", "del_w3000": "tidying WDM 3000 files",
         "sim_w300": "WDM 300 simulation", "prune_w300": "tidying WDM 300 files", "ana_w300": "WDM 300 analyses",
         "del_seed": "tidying files", "nmin": "native-depth reruns"}


def r5(x):
    if x is None:
        return None
    if isinstance(x, (list, tuple, np.ndarray)):
        return [r5(v) for v in x]
    x = float(x)
    return None if not np.isfinite(x) else round(x, 5)


def files(model, s):
    d = os.path.join(SRC, "smoke_s42") if s == 42 else SRC
    p = os.path.join(d, f"pair_{model}_s{s}")
    h = os.path.join(d, f"halos_{model}_s{s}.npz")
    return (p + ".json", p + ".npz", h) if all(os.path.exists(f) for f in (p + ".json", p + ".npz", h)) else None


def summ(r):
    if not r:
        return None
    return dict(n=r.get("n"), median=r5(r.get("ratio")), med_lo=r5(r.get("lo")), med_hi=r5(r.get("hi")),
                mean=r5(r.get("gmean")), mean_lo=r5(r.get("gmean_lo")), mean_hi=r5(r.get("gmean_hi")))


def cm(groups):
    # estimators.KEYED is True: the bootstrap draws are keyed on the inputs (paper convention), so the
    # rng argument is ignored and reruns give identical intervals.
    g = [x for x in groups if len(x[0])]
    return summ(es.combined_median(g, None, 2000)) if g else None


def depth15(model, s):
    """Native depth-15 rerun of one seed (nmin_n256s<S>_n<nmin>_<model>.npz), or None."""
    f = os.path.join(SRC, f"nmin_n256s{s}_n{D15[model][0]}_{model}.npz")
    if not os.path.exists(f):
        return None
    z = np.load(f)
    return (z["lr"], z["units"], z["sub"])


def model_block(model):
    seeds, cum, done = {}, [], []
    pairs = []
    for s in ORDER:
        f = files(model, s)
        if not f and s == 42 and model == "wdm300":         # no 256^3 WDM 300 run exists for seed 42
            seeds[str(s)] = dict(status="not run")
            continue
        if not f:
            seeds[str(s)] = dict(status="pending")
            continue
        J = json.load(open(f[0])); A = dict(np.load(f[1])); H = dict(np.load(f[2]))
        nh = len(H["c_gid"])
        if "p128_lr_excl_over_fof" not in H:                # no 128^3 partner arrays: treat as unmatched
            H["p128_lr_excl_over_fof"] = np.full(nh, np.nan)
        mp = float(H["mp"])
        e = J["field"]["excl_over_fof"]
        halos = []
        for i in range(len(H["c_gid"])):
            p128 = H.get("p128_lr_excl_over_fof")
            halos.append(dict(
                pos=r5(H["c_pos"][i]), fc=int(H["c_fof"][i]), fw=int(H["w_fof"][i]),
                lr=r5(H["lr_excl_over_fof"][i]),
                ap=[r5(H.get(f"lr_ap_clip_{x}", [np.nan] * (i + 1))[i]) for x in FS] + [r5(H["lr_ap_whole"][i])],
                lr128=r5(p128[i]) if p128 is not None else None,
                f128=r5(H["p128_fof_cdm"][i]) if "p128_fof_cdm" in H and np.isfinite(H["p128_fof_cdm"][i]) else None))
        ap = {k: dict(mean=r5(v["mean"]), median=r5(v["median"])) for k, v in J["aperture"].items()}
        seeds[str(s)] = dict(status="done", n_pairs=int(J["n_pairs"]), mp=r5(mp),
                             median=r5(e["ratio"]), med_lo=r5(e["lo"]), med_hi=r5(e["hi"]),
                             mean=r5(e["gmean"]), mean_lo=r5(e["gmean_lo"]), mean_hi=r5(e["gmean_hi"]),
                             p128=J.get("p128"), aperture=ap, halos=halos)
        d15 = depth15(model, s)
        if d15 is not None:
            seeds[str(s)]["depth15"] = summ(es.combined_median([d15], None, 2000))
        pairs.append((A, H, d15)); done.append(s)
        # cumulative pooled estimate after this seed arrived
        c = cm([(a["fdr_excl_over_fof"], a["fdr_units"], a["fdr_sub_excl"]) for a, _, _ in pairs])
        k = [np.isfinite(h["lr_excl_over_fof"]) & np.isfinite(h["p128_lr_excl_over_fof"]) for _, h, _ in pairs]
        same256 = cm([(h["lr_excl_over_fof"][m], h["units"][m], None) for (_, h, _), m in zip(pairs, k)])
        same128 = cm([(h["p128_lr_excl_over_fof"][m], h["units"][m], None) for (_, h, _), m in zip(pairs, k)])
        # matched depth 15: pooled native reruns of the seeds that have one
        d15s = [d for _, _, d in pairs if d is not None]
        dep = cm(d15s) if d15s else None
        if dep is not None:
            dep["seeds"] = [sd for sd, (_, _, d) in zip(done, pairs) if d is not None]
        # aperture profile: pooled mean ln at each radius as a share of the whole-group mean ln, over the
        # pairs finite at every radius (one common set of pairs for all five points)
        keys = [f"ap_clip_{x}" for x in FS] + ["ap_whole"]
        V = np.stack([np.concatenate([a[key] for a, _, _ in pairs]) for key in keys])
        ok = np.all(np.isfinite(V), axis=0)
        prof = [float(V[j][ok].mean()) if ok.any() else None for j in range(len(keys))]
        w = prof[-1]
        cum.append(dict(seeds=list(done), field=c, same256=same256, same128=same128, depth15=dep, ap_n=int(ok.sum()),
                        ap_mean=[r5(np.exp(p)) if p is not None else None for p in prof],
                        ap_share=[r5(p / w) if (p is not None and w) else None for p in prof]))
    return dict(mhm=MODELS[model], seeds=seeds, done=done, cumulative=cum)


NHM = {"wdm3000": (3000, 24000), "wdm300": (300, 2400)}        # own N_hm at 128^3 and 256^3
NMIN256 = {"wdm3000": (20, 1600, 4800), "wdm300": (20, 160)}    # native finder runs at 256^3


def ladder(model):
    """Double ratio against finder depth N_hm / n_min at both resolutions (the depth ladder).
    128^3: the five-seed native n_min sweep; 256^3: pooled native reruns over the seeds that have them, plus
    the per-seed values."""
    out = dict(r128=[], r256=[])
    try:
        n = json.load(open(NMIN))["128^3/L20 (5 seeds)"].get(model, {})
        for k, v in n.items():
            d = v.get("native") if isinstance(v, dict) else None
            if d:
                out["r128"].append(dict(nmin=int(k), depth=r5(NHM[model][0] / int(k)), n=d.get("n"), mean=r5(d["gmean"]),
                                        mean_lo=r5(d.get("gmean_lo")), mean_hi=r5(d.get("gmean_hi")), median=r5(d["ratio"])))
    except (OSError, KeyError) as e:
        print("no 128^3 sweep:", e)
    for nm in NMIN256[model]:
        groups, per = [], {}
        for s in ORDER:
            f = os.path.join(SRC, f"nmin_n256s{s}_n{nm}_{model}.npz")
            if not os.path.exists(f):
                continue
            z = np.load(f); g = (z["lr"], z["units"], z["sub"])
            groups.append(g); per[str(s)] = summ(es.combined_median([g], None, 2000))
        if groups:
            p = cm(groups)
            p.update(nmin=nm, depth=r5(NHM[model][1] / nm), seeds=[int(s) for s in per], per_seed=per)
            out["r256"].append(p)
    # 384^3/L40: native finder reruns of the one big-box run (n_min 20 plus the depth-15 and depth-5 n_min)
    out["r384"] = []
    try:
        d384 = json.load(open(os.path.join(SRC384, "n384_L40_v52.json")))
        c = d384["config"]
        nhm = float(c["nhm_own"][model])
        for nm in [20] + list(c["nmin"][model]):
            f = os.path.join(SRC384, f"nmin_n384L40_n{nm}_{model}.npz")
            if os.path.exists(f):
                z = np.load(f)
                # production rung: the pipeline's own estimate (wider of object and block bootstraps), so the ladder
                # and the n384 cards quote one interval; the reruns use the block bootstrap on the npz
                p = summ(d384[model]["excl_over_fof"]) if nm == 20 else cm([(z["lr"], z["units"], z["sub"])])
                p.update(nmin=nm, depth=r5(nhm / nm))
                out["r384"].append(p)
    except (OSError, KeyError) as e:
        print("no 384^3 ladder:", e)
    for k in ("r128", "r256", "r384"):
        out[k].sort(key=lambda d: d["depth"])
    return out


def n384():
    """Headline numbers of the 384^3/L40 run for all three WDM models (from the pipeline's summary)."""
    try:
        d = json.load(open(os.path.join(SRC384, "n384_L40_v52.json")))
    except OSError:
        return None
    log = os.path.join(SRC384, "pipeline.log")
    txt = open(log, encoding="utf-8", errors="ignore").read() if os.path.exists(log) else ""
    def native(m, dep):
        # native finder rerun at n_min = N_hm / dep (the same files as the ladder), not the post-hoc threshold
        nm = [x for x in d["config"]["nmin"][m] if abs(d["config"]["nhm_own"][m] / x - dep) / dep < 0.05]
        f = os.path.join(SRC384, f"nmin_n384L40_n{nm[0]}_{m}.npz") if nm else None
        if not f or not os.path.exists(f):
            return None
        z = np.load(f)
        r = cm([(z["lr"], z["units"], z["sub"])]); r.update(nmin=nm[0], depth=r5(d["config"]["nhm_own"][m] / nm[0]), native=True)
        return r
    out = dict(n_side=d["config"]["n"], box=d["config"]["box"], seed=d["config"]["seed"],
               done="PIPELINE_DONE" in txt, models={})
    for m in ("wdm3000", "wdm1000", "wdm300"):
        b = d.get(m)
        if not b:
            continue
        sh = b.get("same_haloes", {})
        sat = (b.get("sats") or {}).get("ID", {})
        out["models"][m] = dict(
            mhm=int(m[3:]), n_pairs=b["n_pairs"], nhm=r5(d["config"]["nhm_own"][m]),
            field=summ(b["excl_over_fof"]), depth15=native(m, 15), depth5=native(m, 5),
            m200c=summ(b.get("m200c_over_fof")),
            same=dict(n=sh.get("n"), r384=summ(sh.get("r384")), r256=summ(sh.get("r256"))) if sh else None,
            sats_n=sat.get("n_surviving_both"),
            sats_bound=r5((sat.get("bound") or {}).get("median")))
    return out


def ref128():
    out = {}
    try:
        n = json.load(open(NMIN))["128^3/L20 (5 seeds)"]
        for m in MODELS:
            d = n.get(m, {}).get(D15[m][1], {}).get("native")
            if d:
                out.setdefault(m, {})["depth15"] = dict(n=d.get("n"), nmin=int(D15[m][1]), median=r5(d["ratio"]), med_lo=r5(d["lo"]),
                                                        med_hi=r5(d["hi"]), mean=r5(d["gmean"]), mean_lo=r5(d.get("gmean_lo")),
                                                        mean_hi=r5(d.get("gmean_hi")))
            r = n.get(m, {}).get("20", {}).get("native")
            if r:
                out.setdefault(m, {})["field"] = dict(n=r.get("n"), median=r5(r["ratio"]), med_lo=r5(r["lo"]), med_hi=r5(r["hi"]),
                                                      mean=r5(r["gmean"]), mean_lo=r5(r.get("gmean_lo")), mean_hi=r5(r.get("gmean_hi")),
                                                      per_seed=r5(r.get("per_seed")), n_per_seed=r.get("n_per_seed"))
    except (OSError, KeyError) as e:
        print("no 128^3 native summary:", e)
    try:
        t = json.load(open(AP128))
        for m, mh in MODELS.items():
            d = t.get(f"128_{mh}")
            if d:
                ks = ["clip_0.5", "clip_1.0", "clip_1.5", "clip_2.0", "whole"]
                out.setdefault(m, {})["aperture"] = dict(n=d["n"], mean=[r5(d[k]["mean"]) for k in ks],
                                                         share=[r5(d[k]["share"]) for k in ks])
    except (OSError, KeyError) as e:
        print("no 128^3 aperture profile:", e)
    return out


def main():
    status = {}
    log = os.path.join(SRC, "pipeline.log")
    if os.path.exists(log):
        txt = open(log, encoding="utf-8", errors="ignore").read()
        status["pipeline_done"] = "PIPELINE_DONE" in txt
        status["seeds_done"] = sorted(int(l.split("SEED_DONE")[1].split(":")[0]) for l in txt.splitlines() if "SEED_DONE" in l)
        # stopped only if the latest STOP or ERROR line comes after the latest (re)start; an old STOP.md is not a stop
        last_start = txt.rfind("pipeline start")
        status["stopped"] = max(txt.rfind(" STOP:"), txt.rfind("ERROR:")) > last_start
        # the step running now: the last "== s<seed>_<step> start" line, unless that seed is already done
        import re
        lines = [l for l in txt.splitlines() if l.strip()]
        status["updated"] = lines[-1][:16] if lines else None
        act = None
        for l in reversed(lines):
            mm = re.search(r"== s(\d+)_(\w+) start", l)
            if mm:
                sd, st = int(mm.group(1)), mm.group(2)
                if sd not in status["seeds_done"] and not status["stopped"]:
                    act = dict(seed=sd, step=STEPS.get(st, st.replace("_", " ")), since=l[11:16])
                break
        status["active"] = act
    data = dict(
        note="256^3/L20 five-seed suite (paper v5.2). Built by site/tools/make_bigrun_json.py from the pipeline outputs; rerun after each seed.",
        box=20.0, n_side=256, order=ORDER, radii=[0.5, 1, 1.5, 2], status=status,
        models={m: model_block(m) for m in MODELS}, ref128=ref128(), ladder={m: ladder(m) for m in MODELS}, n384=n384())
    json.dump(data, open(OUT, "w"), separators=(",", ":"))
    for m, b in data["models"].items():
        last = b["cumulative"][-1] if b["cumulative"] else None
        print(f"{m}: seeds done {b['done']}", "" if not last else f"pooled {last['field']}")
    print("wrote", OUT, os.path.getsize(OUT), "bytes")


if __name__ == "__main__":
    main()
