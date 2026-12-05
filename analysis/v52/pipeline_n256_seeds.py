#!/usr/bin/env python
r"""Production pipeline: 256^3/L20 seeds 44, 45, 43, 46 (CDM, WDM M_hm 3000, WDM M_hm 300 in 128^3/L20 particle
masses, i.e. --mhm 24000 / 2400 own particles), exact v5 production settings of cdm_n256_v5 / wdm3000_n256_v5.

Per seed, one step at a time (resumable: state\<step>.done):
  sim_cdm, prune_cdm, sim_w3000, prune_w3000, ana_w3000 (+ native n_min 1600, 4800), del_w3000,
  sim_w300, prune_w300, ana_w300 (+ satellites, native n_min 160), del_seed
Sims: bin\v5\cosmo3d.exe under the GPU lock (C:\cosmo-scratch\GPU_LOCK, same protocol as gpu_run.sh), with
subfind3d.exe watch (--keep 1.0) streaming the snapshots and building trees.
Disk: HARD floors C: >= 15.0 GB, D: >= 2.0 GB. Checked before every step (pause up to 30 min, then STOP with a
note in STOP.md) and every 20 s while a sim runs (kill sim + finder and STOP if a floor breaks).
Deletes only what this pipeline created: the runs' scratch dirs, their finder outputs, n_min work dirs.

    python pipeline_n256_seeds.py [--seeds 44,45,43,46]
"""
import argparse, datetime, glob, hashlib, json, os, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import n256_seeds as N  # noqa: E402
from v51lib import estimators as es  # noqa: E402

BIN = r"C:\cosmo-runs\exp-3d\bin\v5"
SIM = os.path.join(BIN, "cosmo3d.exe")
FINDER = os.path.join(BIN, "subfind3d.exe")
FINDER_NMIN = os.path.join(BIN, "subfind3d_nmin.exe")
R3 = r"C:\cosmo-runs\exp-3d"
SCR = r"C:\cosmo-scratch\3d"
NMIN_WORK = r"C:\cosmo-scratch\nmin3d_n256s"
NMIN_OUT = r"D:\cosmo-scratch\nmin3d_n256s_out"   # 2026-12-03: n_min finder output on D: (C: room too small); snapshots stay hard-linked on C:
LOCK = r"C:\cosmo-scratch\GPU_LOCK"
RUNS = r"C:\cosmo-runs\exp-3d\RUNS_v5.md"
OUT = r"C:\cosmo-runs\analysis_v52\n256_seeds"
STATE = os.path.join(OUT, "state")
LOGF = os.path.join(OUT, "pipeline.log")
FLOOR_C, FLOOR_D = 15.0e9, 2.0e9
NEED = dict(sim=1.15e9, nmin=0.35e9, ana=0.05e9, prune=0.0, delete=0.0)
MODELS = (("cdm", 0), ("wdm3000", 24000), ("wdm300", 2400))


class Stop(Exception):
    pass


def log(msg):
    line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with open(LOGF, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def free(d):
    return shutil.disk_usage(d + ":\\").free


def stop(reason):
    note = (f"# n256 seeds pipeline STOP\n\n{datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n\n{reason}\n\n"
            f"C: free {free('C') / 1e9:.3f} GB (floor 15.0), D: free {free('D') / 1e9:.3f} GB (floor 2.0).\n"
            f"Resume: rerun pipeline_n256_seeds.py (completed steps are skipped).\n")
    open(os.path.join(OUT, "STOP.md"), "w").write(note)
    log("STOP: " + reason)
    raise Stop(reason)


def check_disk(kind, step):
    need = NEED[kind]
    t0 = time.time(); last = -1e9
    while True:
        c, d = free("C"), free("D")
        if kind == "nmin":                       # n_min finder output goes to D:
            if c >= FLOOR_C + 0.02e9 and d - need >= FLOOR_D:
                return
        elif c - need >= FLOOR_C and d >= FLOOR_D:
            return
        if time.time() - last > 600:
            last = time.time()
            log(f"disk pause before {step}: C {c / 1e9:.3f} GB (need {need / 1e9:.2f} above 15.0), D {d / 1e9:.3f} GB")
        if time.time() - t0 > 1800:
            stop(f"not enough disk for step {step}: needs {need / 1e9:.2f} GB above the C: floor")
        time.sleep(60)


def done(step):
    return os.path.exists(os.path.join(STATE, step + ".done"))


def mark(step, info=None):
    with open(os.path.join(STATE, step + ".done"), "w") as f:
        json.dump(info or {}, f, indent=1)


def names(seed):
    return {m: f"{m}_n256_s{seed}" for m, _ in MODELS}


def finder_dir(name):
    return os.path.join(R3, name, "finder")


ARCHIVE = r"D:\cosmo-runs-256"      # 2026-12-03: kept a = 1 snapshots and finder outputs of finished seeds
SCR_D = r"D:\cosmo-scratch\3d"     # 2026-12-03: a run's snapshots go to D: when C: lacks room (finder output stays on C:)


def snap_dir(name):
    d = os.path.join(SCR_D, name)
    return d if os.path.exists(d) else os.path.join(SCR, name)


def pick_scratch(name, step):
    """Snapshot dir for a new run: C: if it has the room, else D:. Returns (dir, --min-free-gb for that drive)."""
    t0 = time.time(); last = -1e9
    while True:
        c, d = free("C"), free("D")
        if c - NEED["sim"] >= FLOOR_C and d >= FLOOR_D:
            return os.path.join(SCR, name), 15.0
        if d - NEED["sim"] >= FLOOR_D and c - 0.35e9 >= FLOOR_C:   # finder output (about 0.2 GB peak) stays on C:
            log(f"{step}: snapshots of {name} go to D: (C {c / 1e9:.3f} GB, D {d / 1e9:.3f} GB)")
            return os.path.join(SCR_D, name), FLOOR_D / 1e9
        if time.time() - last > 600:
            last = time.time()
            log(f"disk pause before {step}: C {c / 1e9:.3f} GB, D {d / 1e9:.3f} GB (need 1.15 GB room on C:, or on D: plus 0.35 on C:)")
        if time.time() - t0 > 1800:
            stop(f"not enough disk for step {step}: needs 1.15 GB room on C: or D:")
        time.sleep(60)


def running(exe):
    out = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {exe}", "/NH"], capture_output=True, text=True).stdout
    return exe.lower() in out.lower()


# ----------------------------------------------------------------------------- GPU lock (gpu_run.sh protocol)
def lock_acquire(label):
    waited = False
    while True:
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"3d {datetime.datetime.now():%Y-%m-%d %H:%M:%S} {label}\n".encode())
            os.close(fd)
            return
        except FileExistsError:
            if not waited:
                try:
                    held = open(LOCK).read().strip()
                except OSError:
                    held = "?"
                log(f"GPU lock held ({held}); waiting")
                waited = True
            time.sleep(120)


def lock_release():
    try:
        os.remove(LOCK)
    except FileNotFoundError:
        pass


def sha16(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


# ----------------------------------------------------------------------------- one simulation + streamed finder
def sim(seed, model, mhm, step):
    name = names(seed)[model]
    S, P = snap_dir(name), os.path.join(R3, name)
    F = finder_dir(name)
    if os.path.exists(os.path.join(S, "COMPLETE")) and os.path.exists(os.path.join(F, "FINDER_DONE.json")) \
            and os.path.exists(os.path.join(S, "snap_a1.0000.bin")):
        return
    if (os.path.exists(S) or os.path.exists(F)) and (running("cosmo3d.exe") or running("subfind3d.exe")):
        stop(f"{step}: partial {name} exists while a cosmo3d.exe / subfind3d.exe process runs; not touching it")
    for d in (S, F):                                   # partial output of an interrupted attempt (ours)
        if os.path.exists(d):
            log(f"{step}: removing partial {d}")
            shutil.rmtree(d)
    S, min_free = pick_scratch(name, step)
    os.makedirs(S); os.makedirs(P, exist_ok=True)
    lock_acquire(name)
    t0 = time.time()
    try:
        log(f"{step}: lock taken; {name} seed {seed} mhm {mhm}")
        fl = open(os.path.join(P, "finder_watch.log"), "w")
        fp = subprocess.Popen([FINDER, "watch", "--snap-dir", S, "--out", F, "--keep", "1.0"], stdout=fl, stderr=subprocess.STDOUT)
        so, se = open(os.path.join(P, "stdout.txt"), "w"), open(os.path.join(P, "stderr.txt"), "w")
        sp = subprocess.Popen([SIM, "run", "--n", "256", "--box", "20", "--seed", str(seed), "--mhm", str(mhm),
                               "--out", S.replace("\\", "/"), "--products", P.replace("\\", "/"), "--min-free-gb", f"{min_free:.1f}"],
                              stdout=so, stderr=se)
        procs = [sp, fp]

        def watchdog(holding):
            c, d = free("C"), free("D")
            if c < FLOOR_C or d < FLOOR_D:
                for p in procs:
                    if p.poll() is None:
                        p.kill()
                if holding:
                    lock_release()
                stop(f"{step}: floor broken while {name} ran (C {c / 1e9:.3f}, D {d / 1e9:.3f}); sim and finder killed")

        while sp.poll() is None:
            watchdog(True); time.sleep(20)
        rc = sp.returncode
        so.close(); se.close()
    finally:
        lock_release()
    wall = time.time() - t0
    log(f"{step}: sim {name} exited rc={rc} after {wall / 60:.1f} min; lock released")
    if rc != 0 or not os.path.exists(os.path.join(S, "COMPLETE")):
        if fp.poll() is None:
            fp.kill()
        stop(f"{step}: simulation {name} failed (rc={rc}); see {P}\\stderr.txt")
    tf = time.time()
    while fp.poll() is None:
        watchdog(False)
        if time.time() - tf > 3600:
            fp.kill(); stop(f"{step}: finder for {name} did not finish within 1 h after the sim")
        time.sleep(20)
    fl.close()
    if not os.path.exists(os.path.join(F, "FINDER_DONE.json")):
        stop(f"{step}: finder for {name} exited without FINDER_DONE.json (rc={fp.returncode})")
    meta = json.load(open(os.path.join(S, "run_meta.json")))
    row = (f"| {name} | {seed} | 256^3 | 20 | {meta['m_p']:e} | {mhm} | {meta['steps']} | {meta['wall_s']:.2f} | {sha16(SIM)} | "
           f"rc={rc}, {datetime.datetime.fromtimestamp(t0):%m-%d %H:%M}..{datetime.datetime.now():%H:%M} incl. lock wait; "
           f"n256-seeds pipeline (analysis_v52/n256_seeds), --min-free-gb 15.0; a = 1 snapshot and finder output deleted after the analyses |\n")
    with open(RUNS, "a", encoding="utf-8") as f:
        f.write(row)
    log(f"{step}: {name} done: {meta['steps']} steps, sim wall {meta['wall_s'] / 60:.1f} min; finder done")


def prune(seed, model):
    """Keep only what the analyses read: a = 1 catalogues + maps, branches, branch tracers (+ small logs)."""
    F = finder_dir(names(seed)[model])
    n = b = 0
    for p in glob.glob(os.path.join(F, "catalogs", "*")):
        base = os.path.basename(p)
        if "a1.0000" in base or base.startswith("cat_"):
            continue
        b += os.path.getsize(p); os.remove(p); n += 1
    t = os.path.join(F, "tree.csv")
    if os.path.exists(t):
        b += os.path.getsize(t); os.remove(t); n += 1
    log(f"prune {names(seed)[model]}: {n} files, {b / 1e6:.0f} MB")


def delete_run(name):
    # 2026-12-03 (Neon physics review): archive the a = 1 snapshot and pruned finder output on D: instead of
    # deleting them, so later particle-level analyses (symmetric matching, AHF, 160-ID satellites) are possible.
    # Falls back to deletion only if D: would drop below its floor.
    b = 0
    dirs = [d for d in (snap_dir(name), finder_dir(name)) if os.path.exists(d)]
    for d in dirs:
        for r, _, fs in os.walk(d):
            b += sum(os.path.getsize(os.path.join(r, f)) for f in fs)
    if free("D") - b - 0.5e9 >= FLOOR_D:
        dst = os.path.join(ARCHIVE, name)
        os.makedirs(dst, exist_ok=True)
        for d, sub in zip((snap_dir(name), finder_dir(name)), ("snap", "finder")):
            if os.path.exists(d):
                t = os.path.join(dst, sub)
                if os.path.exists(t):
                    shutil.rmtree(t)
                shutil.move(d, t)
        log(f"archived {name}: scratch dir and finder output, {b / 1e6:.0f} MB -> {dst}")
        return
    for d in dirs:
        shutil.rmtree(d)
    log(f"deleted {name}: scratch dir and finder output, {b / 1e6:.0f} MB (small products kept in {R3}\\{name}; D: too full to archive)")


# ----------------------------------------------------------------------------- native n_min reruns
def nmin_pair(cname, csnap, wname, wsnap, nmin, label, step):
    tag = f"nmin_{label}"
    if os.path.exists(os.path.join(OUT, tag + ".json")):
        return
    check_disk("nmin", step + f"|n{nmin}")
    outs = {}
    for run, snap in ((cname, csnap), (wname, wsnap)):
        sd = os.path.join(link_root(snap), "snaps", run)      # hard links must be on the snapshot's own drive
        os.makedirs(sd, exist_ok=True)
        for f in ("snap_a1.0000.bin", "snap_a1.0000.json", "snap_a1.0000.done"):
            dst = os.path.join(sd, f)
            if not os.path.exists(dst):
                os.link(os.path.join(snap, f), dst)          # hard link, no extra disk
        out = os.path.join(NMIN_OUT, f"n{nmin}", run, "finder")
        if not os.path.exists(os.path.join(out, "FINDER_DONE.json")):
            if os.path.exists(out):
                shutil.rmtree(out)
            t0 = time.time()
            with open(os.path.join(link_root(snap), f"n{nmin}_{run}.err"), "w") as err:
                subprocess.run([FINDER_NMIN, "watch", "--snap-dir", sd, "--out", out, "--keep", "1.0", "--no-delete", "--final-a", "1.0",
                                "--idle-timeout", "5", "--nmin", str(nmin)], stdout=subprocess.DEVNULL, stderr=err, check=True)
            log(f"  n_min {nmin} finder {run}: {time.time() - t0:.0f} s")
            if free("C") < FLOOR_C or free("D") < FLOOR_D:
                shutil.rmtree(os.path.join(NMIN_OUT, f"n{nmin}"), ignore_errors=True)
                stop(f"{step}: C: below floor after the n_min {nmin} finder of {run}")
        outs[run] = out
    m = N.analyse_nmin(outs[cname], outs[wname], nmin, label, OUT)
    log(f"  {tag}: pairs {m['n_pairs']} median {m['median']:.4f} mean {m['gmean']:.4f}")
    shutil.rmtree(os.path.join(NMIN_OUT, f"n{nmin}"), ignore_errors=True)


def link_root(snap):
    return NMIN_WORK if os.path.splitdrive(snap)[0].upper() == "C:" else r"D:\cosmo-scratch\nmin3d_n256s_links"


def nmin_cleanup():
    shutil.rmtree(NMIN_WORK, ignore_errors=True)       # hard links and logs only
    shutil.rmtree(r"D:\cosmo-scratch\nmin3d_n256s_links", ignore_errors=True)   # hard links only
    shutil.rmtree(NMIN_OUT, ignore_errors=True)        # n_min finder outputs (this pipeline's own)


# ----------------------------------------------------------------------------- analyses
def ana(seed, model, step):
    nm = names(seed)
    c, w = nm["cdm"], nm[model]
    label = f"{model}_s{seed}"
    r128 = (finder_dir(f"cdm_s{seed}"), finder_dir(f"{model}_s{seed}"))
    if not os.path.exists(os.path.join(OUT, f"pair_{label}.json")):
        check_disk("ana", step)
        s = N.analyse_pair(finder_dir(c), snap_dir(c), finder_dir(w), snap_dir(w), label, OUT, r128=r128)
        e = s["field"]["excl_over_fof"]
        log(f"  pair {label}: {s['n_pairs']} pairs, excl/FoF median {e['ratio']:.4f} mean {e['gmean']:.4f}; "
            f"aperture mean " + ", ".join(f"{k[3:]} {v['mean']:.4f}" for k, v in s["aperture"].items() if k.startswith("ap_clip") or k == "ap_whole")
            + f"; 128 partner {s.get('p128')}")
    if model == "wdm300" and not os.path.exists(os.path.join(OUT, f"sats_{label}.json")):
        check_disk("ana", step)
        s = N.analyse_sats(finder_dir(c), snap_dir(c), finder_dir(w), snap_dir(w), label, OUT)
        if "ID" in s:
            log(f"  sats {label}: window pairs {s['n_pairs_window']}, ID surviving-both {s['ID']['n_surviving_both']}, "
                f"bound {s['ID']['bound'].get('median')}, rJ {s['ID']['rJ'].get('median')}, rJbg {s['ID']['rJbg'].get('median')}; "
                f"Table 7 retained (all) {s['table7_retained'].get('ratio')}")
        else:
            log(f"  sats {label}: {s.get('status')}")
    # (b) n_min 20 = production catalogues (add-back arrays), then native reruns
    if not os.path.exists(os.path.join(OUT, f"nmin_n256s{seed}_n20_{model}.json")):
        m = N.analyse_nmin(finder_dir(c), finder_dir(w), 20, f"n256s{seed}_n20_{model}", OUT)
        log(f"  nmin_n256s{seed}_n20_{model}: pairs {m['n_pairs']} mean {m['gmean']:.4f}")
    for nmin in ((1600, 4800) if model == "wdm3000" else (160,)):
        nmin_pair(c, snap_dir(c), w, snap_dir(w), nmin, f"n256s{seed}_n{nmin}_{model}", step)
    nmin_cleanup()


def seed_summary(seed):
    out = {}
    for model in ("wdm3000", "wdm300"):
        p = os.path.join(OUT, f"pair_{model}_s{seed}.json")
        if os.path.exists(p):
            s = json.load(open(p))
            out[model] = dict(n_pairs=s["n_pairs"], excl_over_fof=s["field"]["excl_over_fof"], aperture=s["aperture"], p128=s.get("p128"),
                              depth15=s["depth"].get("depth_R15"), depth5=s["depth"].get("depth_R5"))
        for f in glob.glob(os.path.join(OUT, f"nmin_n256s{seed}_n*_{model}.json")):
            m = json.load(open(f)); out.setdefault(model, {})[f"native_n{m['nmin']}"] = dict(n=m["n_pairs"], median=m["median"], mean=m["gmean"])
    p = os.path.join(OUT, f"sats_wdm300_s{seed}.json")
    if os.path.exists(p):
        out["sats_wdm300"] = json.load(open(p))
    json.dump(N.jsonable(out), open(os.path.join(OUT, f"seed{seed}_summary.json"), "w"), indent=1)
    return out


# ----------------------------------------------------------------------------- pooled
def pooled(seeds):
    def cm(groups):
        g = [x for x in groups if len(x[0])]
        if not g:
            return None
        r = es.combined_median(g, None, 2000)
        keep = ("n", "ratio", "lo", "hi", "lo95", "hi95", "gmean", "gmean_lo", "gmean_hi", "p_sub", "p_sub_lo",
                "p_sub_hi", "cond_mean_ln", "mean_ln_nosub", "frac_tie", "per_seed", "n_per_seed",
                "cluster_wilcoxon_p", "cluster_sign_p")              # 2026-12-03: Neon review, keep Table 6 fields
        return {k: r.get(k) for k in keep if k in r}
    res = {}
    seeds = [s for s in dict.fromkeys(seeds) if s != 42]               # no double-counting of seed 42
    for model, ss in (("wdm3000", [42] + list(seeds)), ("wdm300", list(seeds))):
        pairs, labs = [], []
        for s in ss:
            f = os.path.join(OUT, f"pair_{model}_s{s}.npz") if s != 42 else os.path.join(OUT, "smoke_s42", f"pair_{model}_s42.npz")
            h = f.replace("pair_", "halos_")
            if os.path.exists(f):
                pairs.append((dict(np.load(f)), dict(np.load(h)))); labs.append(s)
        if not pairs:
            continue
        r = dict(seeds=labs, n_pairs_per_seed=[len(p[1]["c_gid"]) for p in pairs])
        for q in ("excl_over_fof", "incl_over_fof", "m200c_over_fof", "m200m_over_fof", "m200c_over_m200m"):
            if any("fdr_" + q not in a for a, _ in pairs):
                continue
            r["field_" + q] = cm([(a["fdr_" + q], a["fdr_units"], a["fdr_sub_excl"] if q == "excl_over_fof" else None) for a, _ in pairs])
        dn = sorted({k[4:-3] for a, _ in pairs for k in a if k.startswith("dep_") and k.endswith("_lr")})
        r["depth_addback"] = {d: cm([(a[f"dep_{d}_lr"], a[f"dep_{d}_units"], a[f"dep_{d}_sub"]) for a, _ in pairs if f"dep_{d}_lr" in a]) for d in dn}
        r["aperture"] = {}
        for k in [k_ for k_ in pairs[0][0] if k_.startswith("ap_")]:
            x = np.concatenate([a[k] for a, _ in pairs]); x = x[np.isfinite(x)]
            r["aperture"][k] = dict(n=int(len(x)), median=float(np.exp(np.median(x))), mean=float(np.exp(x.mean())),
                                    cm=cm([(a[k][np.isfinite(a[k])], a["fdr_units"][np.isfinite(a[k])], None) for a, _ in pairs]))
        # 256^3 vs 128^3 on the same haloes (position-matched CDM groups, their own WDM partners)
        g256, g128, gd = [], [], []
        for _, h in pairs:
            k = np.isfinite(h["lr_excl_over_fof"]) & np.isfinite(h["p128_lr_excl_over_fof"])
            g256.append((h["lr_excl_over_fof"][k], h["units"][k], None)); g128.append((h["p128_lr_excl_over_fof"][k], h["units"][k], None))
            gd.append((h["lr_excl_over_fof"][k] - h["p128_lr_excl_over_fof"][k], h["units"][k], None))
        r["same_haloes"] = dict(n=int(sum(len(x[0]) for x in g256)), n_per_seed=[int(len(x[0])) for x in g256],
                                n_256_pairs_unmatched=int(sum(len(h["c_gid"]) for _, h in pairs) - sum(len(x[0]) for x in g256)),
                                r256=cm(g256), r128=cm(g128), r256_over_r128=cm(gd))
        # 2026-12-04 Neon numbers audit: the same comparison restricted to 128^3 partners inside the 128^3 window
        if all("p128_in_window" in h for _, h in pairs):
            w256, w128 = [], []
            for _, h in pairs:
                k = np.isfinite(h["lr_excl_over_fof"]) & np.isfinite(h["p128_lr_excl_over_fof"]) & h["p128_in_window"].astype(bool)
                w256.append((h["lr_excl_over_fof"][k], h["units"][k], None)); w128.append((h["p128_lr_excl_over_fof"][k], h["units"][k], None))
            r["same_haloes_in_128_window"] = dict(n=int(sum(len(x[0]) for x in w256)), r256=cm(w256), r128=cm(w128))
        # native n_min vs add-back
        nat = {}
        for f in glob.glob(os.path.join(OUT, f"nmin_n256s*_n*_{model}.npz")):
            b = os.path.basename(f)[5:-4].split("_")
            s, n = int(b[0][5:]), int(b[1][1:])
            if s in labs:
                nat.setdefault(n, []).append(dict(np.load(f)))
        r["native_nmin"] = {}
        mhm = 24000.0 if model == "wdm3000" else 2400.0
        for n, zs in sorted(nat.items()):
            d = dict(n_seeds=len(zs), depth=mhm / n, native=cm([(z["lr"], z["units"], z["sub"]) for z in zs]))
            ab = [a for a, _ in pairs]
            match = [k[4:-4] for k in ab[0] if k.startswith("dep_") and k.endswith("_thr") and abs(float(ab[0][k]) - n) < 0.5]
            if match:
                d["addback_" + match[0]] = cm([(a[f"dep_{match[0]}_lr"], a[f"dep_{match[0]}_units"], a[f"dep_{match[0]}_sub"]) for a in ab])
            r["native_nmin"][str(n)] = d
        res[model] = r
    sa = [(s, dict(np.load(os.path.join(OUT, f"sats_wdm300_s{s}.npz")))) for s in seeds if os.path.exists(os.path.join(OUT, f"sats_wdm300_s{s}.npz"))]
    if sa:
        res["sats_wdm300"] = dict(seeds=[s for s, _ in sa], t3=N.sat_summary([a for _, a in sa], [s for s, _ in sa]),
                                  table7_ids=N.table7_pooled([a for _, a in sa], [s for s, _ in sa], True),
                                  table7_all=N.table7_pooled([a for _, a in sa], [s for s, _ in sa], False))
    json.dump(N.jsonable(res), open(os.path.join(OUT, "n256_seeds_v52.json"), "w"), indent=1)
    return res


# ----------------------------------------------------------------------------- main
def run_seed(seed):
    nm = names(seed)
    steps = [("sim_cdm", lambda: sim(seed, "cdm", 0, f"s{seed}|sim_cdm")),
             ("prune_cdm", lambda: prune(seed, "cdm")),
             ("sim_w3000", lambda: sim(seed, "wdm3000", 24000, f"s{seed}|sim_w3000")),
             ("prune_w3000", lambda: prune(seed, "wdm3000")),
             ("ana_w3000", lambda: ana(seed, "wdm3000", f"s{seed}|ana_w3000")),
             ("del_w3000", lambda: delete_run(nm["wdm3000"])),
             ("sim_w300", lambda: sim(seed, "wdm300", 2400, f"s{seed}|sim_w300")),
             ("prune_w300", lambda: prune(seed, "wdm300")),
             ("ana_w300", lambda: ana(seed, "wdm300", f"s{seed}|ana_w300")),
             ("del_seed", lambda: (delete_run(nm["wdm300"]), delete_run(nm["cdm"])))]
    kinds = dict(ana_w3000="ana", ana_w300="ana")     # sim steps: pick_scratch() checks C: or D: room itself
    for st, fn in steps:
        key = f"s{seed}_{st}"
        if done(key):
            continue
        check_disk(kinds.get(st, "delete"), key)
        log(f"== {key} start (C {free('C') / 1e9:.3f} GB, D {free('D') / 1e9:.3f} GB)")
        fn()
        mark(key, dict(c_free=free("C"), d_free=free("D")))
        log(f"== {key} done (C {free('C') / 1e9:.3f} GB)")
    s = seed_summary(seed)
    log(f"SEED_DONE {seed}: " + json.dumps(N.jsonable({m: {k: v for k, v in d.items() if k in ("n_pairs", "excl_over_fof")} for m, d in s.items() if m != "sats_wdm300"}))[:2000])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="44,45,43,46")
    ap.add_argument("--pooled-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(STATE, exist_ok=True)
    seeds = [int(x) for x in a.seeds.split(",")]
    try:
        if not a.pooled_only:
            log(f"pipeline start: seeds {seeds}; C {free('C') / 1e9:.3f} GB, D {free('D') / 1e9:.3f} GB")
            if not done("s42_nmin"):          # existing seed-42 pair (read-only; hard links) for the pooled n_min results
                c42, w42 = os.path.join(R3, "cdm_n256_v5"), os.path.join(R3, "wdm3000_n256_v5")
                if not os.path.exists(os.path.join(OUT, "nmin_n256s42_n20_wdm3000.json")):
                    N.analyse_nmin(os.path.join(c42, "finder"), os.path.join(w42, "finder"), 20, "n256s42_n20_wdm3000", OUT)
                for nmin in (1600, 4800):
                    nmin_pair("cdm_n256_v5", c42, "wdm3000_n256_v5", w42, nmin, f"n256s42_n{nmin}_wdm3000", "s42_nmin")
                nmin_cleanup(); mark("s42_nmin")
            for s in seeds:
                run_seed(s)
        pooled(seeds)
        log("PIPELINE_DONE (pooled results in n256_seeds_v52.json)")
    except Stop:
        sys.exit(3)
    except Exception as e:
        import traceback
        log("ERROR: " + "".join(traceback.format_exception(e))[-3000:])
        lock_release() if os.path.exists(LOCK) and "_n256_s" in open(LOCK).read() else None
        sys.exit(1)


if __name__ == "__main__":
    main()
