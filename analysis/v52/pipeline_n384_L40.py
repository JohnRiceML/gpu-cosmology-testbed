#!/usr/bin/env python
r"""384^3/L40 seed 42 (paper v5.2): CDM, WDM M_hm 3000, 300, then 1000 (M_hm in 128^3/L20 = 256^3/L40 particle
masses, i.e. --mhm 10125 / 1012.5 / 3375 own particles, the same physical M_hm as wdm*_L40), with the
non-integer mesh ratio build bin\v5\cosmo3d_384.exe (mesh 512 = 4/3 n; production untouched).

    python pipeline_n384_L40.py validate                  GPU checks (each under the GPU lock, ~20-25 min in all)
    python pipeline_n384_L40.py run [--skip-1000]
    python pipeline_n384_L40.py summary

PM scheme of the 384 build (cosmo3d_384 v3, beat remedy b; D:\cosmo-build\cosmo3d_384.patch): on the fractional
ratio (P % n != 0, mesh 512 = 4/3 n) the PM force is the average of two TSC grids at mesh offsets 0.25 / 0.75 cell
(interlacing cancels the odd aliases of the displaced lattice for ALL sidebands k_b + p; TSC suppresses the even
ones). Remedy (a) (zeroing the 6 axial modes) was withdrawn: on displaced 2LPT particles (sigma_Psi,x = 0.51 lat
at a = 1/64, k_n sigma = 3.2 rad) the beat lives in the sidebands and (a) left it unchanged (review M1; CPU model
`cosmo3d beatcpu`). The integer path (production) is unchanged.

validate (removes VALIDATED.json first; writes it only if every gating test passes, with the binary's sha256):
  T0  meshcheck: identical particle positions through the fractional path (side 48 / mesh 64 and 384 / 512) and
      the production integer path (side = mesh) forced onto the same interlaced-TSC kernel: every slot, all axes,
      all l mod 3 residues, both mesh wraps; PM-only strict (rms 1e-4, max 1e-3), with PP gated at rms 1e-3 /
      q99.9 1e-2 for 384 (f32 position rounding). T0b fracpm: GPU fractional-path PM force on displaced 2LPT ICs
      (96^3 on 128^3, L 10) equals the f64 CPU model of interlaced TSC (rel rms < 3e-4) and the CDM IC force has no
      beat-cap excess (label-space cap/control <= 1.5; pre-remedy CIC ~100)
  T1  byte identity: 128^3/L20 seed 42 CDM to a = 1, production cosmo3d.exe vs cosmo3d_384.exe (32 snapshots,
      step sequence) -- the integer-ratio path is unchanged
  T1b determinism of the fractional path: cosmo3d_384 determinism, 48^3 (mesh 64) to a = 0.2, two runs
  T2  two-particle force vs Ewald at 384^3/L40 (interlaced TSC) and 256^3/L40 (production CIC), same pairs:
      384 per bin no worse than 256 (rms <= 1.2x + 1e-4, max <= 1.5x + 1e-4) and absolute (rms <= 3e-3, max <= 1e-2
      for r >= 0.5 cells). The old pair-by-pair identity test is dropped: the kernels differ by design (CPU model
      `cosmo3d pairpm`: interlaced-TSC PM pair error 60-80x below CIC in every r bin)
  T3  384^3/L40 and 256^3/L40 seed 42 CDM to a = 0.1: raw P(k) ratio (< 0.5% at k <= 1, < 1% at k <= 2, no 3%
      spike for 2 < k <= 15), axial modes (1,0,0) ... (0,0,2) amplitude and phase (< 2e-3); mesh 512 asserted; GPU memory, step time
  T4  4/3 beat, GATING. (i) latticeforce 384 (pm_scheme=interlaced_tsc) and 256 (pm_scheme=cic): bare-lattice
      rms |g| <= BEAT_GATE lattice_g (pre-remedy 0.0304 G m/lat^2; interlaced TSC 6.1e-4 in the CPU model, the
      surviving even alias, plus an f32 floor ~1e-4), beat/IC <= beat_over_ic for BOTH CDM and WDM lines (pre
      2.6e-3, expected ~5e-5), the displaced-IC gate IC_BEAT_GATE CDM (label-space force cap/control <= 1.5; pre
      ~90-100, expected ~0.97) must PASS; 256 must stay ~0. (ii) WDM 3000 at 384^3 and 256^3 (same phases) to
      a = 0.15 and the T3 CDM runs: beat-family and k_beat-shell (|k - 20.1| <~ 1.3 h/Mpc) power, 384 on a 384 mesh
      vs 256 on a 512 mesh; at WDM a = 0.1, 0.15 and CDM a = 0.1 all three families must be present and finite,
      every 384 family <= family_ratio x its shell median (and x the 256 value), shell 384/256 finite and <=
      shell_ratio, and every beatcheck rc == 0 (fail closed). Pre-remedy axial family/median 51357 (WDM 0.1), 2411
      (0.15), 375 (CDM 0.1); expected O(1-10) now, like the 256 reference (12.8, 0.83, 2.0). Older VALIDATED files
      are renamed VALIDATED_<tag>_<sha8>.json; `run` needs a validate of the current binary.
run (resumable, state\<step>.done): sim_cdm, sim_w3000, ana_w3000, sim_w300, ana_w300, sim_w1000, ana_w1000
  Snapshots and finder output on D:\cosmo-runs-384\<run> (a = 1 snapshot kept for AHF); small products in
  C:\cosmo-runs\exp-3d\<run>; compact analysis results in C:\cosmo-runs\analysis_v52\n384_L40 (n384_L40.py):
  (a) d3 field double ratios + depth tests, (b) native n_min at depth 15 and 5, (c) aperture profile,
  (d) satellite retained fraction, (e) per-halo arrays with the 256^3/L40 partner's ratio.
Disk floors (HARD): C: >= 15.0 GB, D: >= 2.0 GB; checked before every step and every 5 s while a GPU job or a
finder runs. The sim pauses itself before a snapshot below D: 3.0 GB (--min-free-gb 3.0).
GPU lock: C:\cosmo-scratch\GPU_LOCK, protocol of bin\v5\gpu_run.sh; this driver removes the lock only if it
still holds its own token, and only after its GPU child has exited.
"""
import argparse, csv, datetime, glob, hashlib, json, os, re, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import n256_seeds as N  # noqa: E402
import n384_L40 as L  # noqa: E402
from v51lib import estimators as es  # noqa: E402

BIN = r"C:\cosmo-runs\exp-3d\bin\v5"
SIM = os.path.join(BIN, "cosmo3d_384.exe")
SIM_PROD = os.path.join(BIN, "cosmo3d.exe")
FINDER = os.path.join(BIN, "subfind3d.exe")
FINDER_NMIN = os.path.join(BIN, "subfind3d_nmin.exe")
R3 = r"C:\cosmo-runs\exp-3d"
RD = r"D:\cosmo-runs-384"                      # snapshots + finder output
NMIN_D = r"D:\cosmo-scratch\nmin3d_n384"       # n_min hard links + finder output (deleted after each pair)
TEST = r"D:\cosmo-test384"
LOCK = r"C:\cosmo-scratch\GPU_LOCK"
RUNS = r"C:\cosmo-runs\exp-3d\RUNS_v5.md"
OUT = r"C:\cosmo-runs\analysis_v52\n384_L40"
STATE = os.path.join(OUT, "state")
LOGF = os.path.join(OUT, "pipeline.log")
VALID = os.path.join(OUT, "VALIDATED.json")
FLOOR_C, FLOOR_D = 15.0e9, 2.0e9
SIM_MIN_FREE_GB = 3.0                          # cosmo3d pauses before a snapshot below this (D:), 1 GB above the floor
N_SIDE, BOX, SEED = 384, 40, 42
# room needed above the floors (bytes) before a step starts
NEED_D = dict(sim=8.0e9, nmin=3.5e9, ana=0.0, test=10.0e9)
NEED_C = dict(sim=0.2e9, nmin=0.05e9, ana=0.1e9, test=0.1e9)
MODELS = {"cdm": 0, "wdm3000": 3000, "wdm300": 300, "wdm1000": 1000}      # M_hm in 128^3/L20 particle masses
MP_RATIO = (BOX / 20.0) ** 3 * (128.0 / N_SIDE) ** 3                     # own m_p / 128^3-L20 m_p (8/27), as main.rs
NHM_OWN = {"wdm3000": 10125.0, "wdm300": 1012.5, "wdm1000": 3375.0}     # = M_hm / MP_RATIO, exact
NMIN = {m: (int(n / 15 + 0.5), int(n / 5 + 0.5)) for m, n in NHM_OWN.items()}   # depth 15 and 5, half up
POLL = 5.0
BEAT_FLAG = dict(shell_ratio=3.0, family_ratio=10.0)   # T4 beat-family / shell thresholds (gating since the remedy)
# T4 bare-lattice gates for interlaced TSC: G m/lat^2 and fraction of the a_init IC force. ~3x above the expected
# residual (6.1e-4 even alias in the CPU model + f32 floor ~1e-4), 15x below the pre-remedy CIC beat (0.0304,
# beat/IC 2.6e-3): a scheme that is off fails clearly, f32 noise never does. ic_cap: CDM IC-force label-space
# cap/control (beat-free ~1, interlaced TSC 0.97 at 96^3, pre-remedy CIC ~100)
BEAT_GATE = dict(lattice_g=2.0e-3, beat_over_ic=2.0e-4, ic_cap=1.5, scheme="interlaced_tsc")
FAMILIES = ("axial (b,0,0)", "face diag (b,b,0)", "body diag (b,b,b)")


class Stop(Exception):
    pass


def log(msg):
    line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with open(LOGF, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def free(d):
    return shutil.disk_usage(d + ":\\").free


def atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def json_ok(path, key=None):
    try:
        d = json.load(open(path))
        return key is None or key in d
    except (OSError, ValueError):
        return False


def stop(reason):
    open(os.path.join(OUT, "STOP.md"), "w").write(
        f"# n384 L40 pipeline STOP\n\n{datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n\n{reason}\n\nC: free {free('C') / 1e9:.3f} GB (floor 15.0), "
        f"D: free {free('D') / 1e9:.3f} GB (floor 2.0).\nResume: rerun the same command (completed steps are skipped).\n")
    log("STOP: " + reason)
    raise Stop(reason)


def floors_ok():
    return free("C") >= FLOOR_C and free("D") >= FLOOR_D


def check_disk(kind, step):
    t0, last = time.time(), -1e9
    while True:
        c, d = free("C"), free("D")
        if c - NEED_C[kind] >= FLOOR_C and d - NEED_D[kind] >= FLOOR_D:
            return
        if time.time() - last > 600:
            last = time.time()
            log(f"disk pause before {step}: C {c / 1e9:.3f} GB, D {d / 1e9:.3f} GB (needs {NEED_C[kind] / 1e9:.2f} / {NEED_D[kind] / 1e9:.2f} GB above the floors)")
        if time.time() - t0 > 1800:
            stop(f"not enough disk for {step}")
        time.sleep(60)


def done(step):
    return os.path.exists(os.path.join(STATE, step + ".done"))


def mark(step, info=None):
    atomic_json(info or {}, os.path.join(STATE, step + ".done"))


def name(model):
    return f"{model}_n384_L40"


def snap_dir(model):
    return os.path.join(RD, name(model))


def finder_dir(model):
    return os.path.join(RD, name(model), "finder")


def running(exe):
    out = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {exe}", "/NH"], capture_output=True, text=True).stdout
    return exe.lower() in out.lower()


def clean_env():
    """Environment for cosmo3d: no inherited COSMO3D_* overrides (mesh, offset, sigma8, no-PP, modes, dump)."""
    return {k: v for k, v in os.environ.items() if not k.upper().startswith("COSMO3D_")}


# ----------------------------------------------------------------------------- GPU lock (gpu_run.sh protocol, owner token)
_TOKEN = None


def lock_acquire(label):
    global _TOKEN
    os.makedirs(os.path.dirname(LOCK), exist_ok=True)
    tok = f"3d {datetime.datetime.now():%Y-%m-%d %H:%M:%S} {label} pid {os.getpid()} t {time.time():.6f}\n"
    t0, last = time.time(), -1e9
    while True:
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, tok.encode())
            os.close(fd)
            _TOKEN = tok
            if time.time() - t0 > 1:
                log(f"GPU lock taken for {label} after {(time.time() - t0) / 60:.1f} min")
            return
        except FileExistsError:
            if time.time() - last > 600:
                last = time.time()
                try:
                    held = open(LOCK).read().strip()
                except OSError:
                    held = "?"
                log(f"GPU lock held ({held}); {label} waiting")
            time.sleep(10)


def lock_release():
    """Remove the lock only if it still carries this process's token (never another job's lock)."""
    global _TOKEN
    if _TOKEN is None:
        return
    try:
        if open(LOCK).read() == _TOKEN:
            os.remove(LOCK)
        else:
            log("lock_release: GPU_LOCK no longer ours; left in place")
    except FileNotFoundError:
        pass
    _TOKEN = None


def kill_wait(p):
    if p is not None and p.poll() is None:
        p.kill()
        try:
            p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            pass


def sha(p, n=64):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()[:n]


def locked(label, cmd, stdout, watch=None, timeout=3600):
    """One GPU command under the lock with the disk watchdog. The child is killed and waited for before the lock
    is released on every exit path. Returns rc."""
    lock_acquire(label)
    p = None
    try:
        with open(stdout, "w") as so:
            p = subprocess.Popen(cmd, stdout=so, stderr=subprocess.STDOUT, env=clean_env())
            t0 = time.time()
            while p.poll() is None:
                if watch:
                    watch()
                if not floors_ok():
                    kill_wait(p)
                    stop(f"{label}: floor broken (C {free('C') / 1e9:.3f}, D {free('D') / 1e9:.3f}); process killed")
                if time.time() - t0 > timeout:
                    kill_wait(p)
                    stop(f"{label}: exceeded {timeout} s; process killed")
                time.sleep(1)
        return p.returncode
    finally:
        kill_wait(p)
        lock_release()


def cpu(cmd, stdout, timeout=3600):
    """A CPU-only cosmo3d command (no lock), with the disk watchdog."""
    with open(stdout, "w") as so:
        p = subprocess.Popen(cmd, stdout=so, stderr=subprocess.STDOUT, env=clean_env())
        try:
            t0 = time.time()
            while p.poll() is None:
                if not floors_ok() or time.time() - t0 > timeout:
                    kill_wait(p)
                    stop(f"{cmd[1]}: floor broken or timeout; killed")
                time.sleep(1)
        finally:
            kill_wait(p)
    return p.returncode


def rmtree_own(d):
    if os.path.exists(d):
        shutil.rmtree(d)


# ----------------------------------------------------------------------------- validate
def read_pk(p):
    """k, raw measured P (no Poisson shot-noise subtraction: near-lattice particles at a = 0.1 are sub-Poisson, and
    subtracting L^3/N biases P384/P256 by the shot/P ratio of the 256 run, 1.4% at k = 1.9), P_lin."""
    r = list(csv.DictReader(open(p)))
    return (np.array([float(x["k_h_per_mpc"]) for x in r]), np.array([float(x["p_meas"]) for x in r]),
            np.array([float(x["p_lin"]) for x in r]))


def t0_meshcheck(res):
    t = {}
    for lab, args in (("n48_amp1_pp", ["--n", "48", "--box", "20", "--amp", "1"]), ("n48_amp24_pp", ["--n", "48", "--box", "20", "--amp", "24"]),
                      ("n48_amp1_pm", ["--n", "48", "--box", "20", "--amp", "1", "--no-pp"]),
                      ("n384_amp1_pm", ["--n", "384", "--box", "40", "--amp", "1", "--no-pp"]),
                      ("n384_amp1_pp", ["--n", "384", "--box", "40", "--amp", "1"])):
        out = os.path.join(TEST, f"meshcheck_{lab}.txt")
        for f in (out, out + ".log"):
            if os.path.exists(f):
                os.remove(f)
        rc = locked(f"t384_meshcheck_{lab}", [SIM, "meshcheck", *args, "--out", out], out + ".log", timeout=1200)
        txt = open(out).read() if os.path.exists(out) else ""
        line = next((x.strip() for x in txt.splitlines() if "RESULT" in x), None)
        t[lab] = dict(rc=rc, result=line, report=txt)
        log(f"T0 meshcheck {lab}: rc={rc} {line}")
    def ok(lab, v):
        if not v["result"]:
            return False
        if lab != "n384_amp1_pp":
            return v["rc"] == 0 and v["result"].endswith("PASS")
        # 384 with PP: the reference stores particles on the 512 lattice with displacements up to L/2, so absolute f32
        # positions (ulp(40) = 3.8e-6 Mpc/h) differ by ~1e-6 Mpc/h between the two representations; close PP pairs
        # (r ~ eps = 3.5e-3) then differ at 1e-3. The mesh path itself is gated by the PM-only checks (48 and 384).
        # rc 1 = the strict PP gate inside meshcheck failed (expected here); anything else is an abnormal exit
        m = re.search(r"rms ([\d.e+-]+) q99.9 ([\d.e+-]+)", v["result"])
        return v["rc"] in (0, 1) and bool(m) and float(m.group(1)) < 1e-3 and float(m.group(2)) < 1e-2
    t["pass_"] = all(ok(k, v) for k, v in t.items())
    # T0b fracpm: GPU interlaced-TSC PM on displaced 2LPT ICs == f64 CPU model; CDM IC force without beat-cap excess
    for lab, mhm in (("fracpm_n96_cdm", "0"), ("fracpm_n96_wdm", "10125")):
        out = os.path.join(TEST, f"{lab}.txt")
        for f in (out, out + ".log"):
            if os.path.exists(f):
                os.remove(f)
        rc = locked(f"t384_{lab}", [SIM, "fracpm", "--n", "96", "--box", "10", "--mhm", mhm, "--out", out], out + ".log", timeout=600)
        txt = open(out).read() if os.path.exists(out) else ""
        good = rc == 0 and "RESULT -> PASS" in txt
        t[lab] = dict(rc=rc, report=txt, pass_=good)
        log(f"T0b {lab}: rc={rc} -> {'PASS' if good else 'FAIL'}\n{txt}")
        t["pass_"] = t["pass_"] and good
    res["T0_meshcheck"] = t
    return t["pass_"]


def t1_identity(res):
    t1 = {}
    for b, exe in (("prod", SIM_PROD), ("new", SIM)):
        d = os.path.join(TEST, f"ident_{b}")
        rmtree_own(d); os.makedirs(d)
        t0 = time.time()
        rc = locked(f"t384_ident_{b}", [exe, "run", "--n", "128", "--box", "20", "--seed", "42", "--mhm", "0", "--out", d], d + ".out", timeout=1800)
        t1[b] = dict(rc=rc, wall=time.time() - t0)
        log(f"T1 {b}: rc={rc} {time.time() - t0:.0f} s")
    da, db = os.path.join(TEST, "ident_prod"), os.path.join(TEST, "ident_new")
    bins = sorted(os.path.basename(p) for p in glob.glob(os.path.join(da, "snap_a*.bin")))
    same = [b for b in bins if os.path.exists(os.path.join(db, b)) and sha(os.path.join(da, b)) == sha(os.path.join(db, b))]
    try:
        rows = lambda d: [r[:5] for r in csv.reader(open(os.path.join(d, "steps.csv")))]
        ra, rb = rows(da), rows(db)
        steps_same, nsteps = ra == rb, len(ra) - 1
    except OSError:
        steps_same, nsteps = False, 0
    t1.update(n_snapshots=len(bins), n_identical=len(same), steps_identical=steps_same, n_steps=nsteps)
    t1["pass_"] = t1["prod"]["rc"] == 0 and t1["new"]["rc"] == 0 and len(bins) == 32 and len(same) == 32 and steps_same
    log(f"T1: {len(same)}/{len(bins)} snapshots byte-identical, step sequence identical: {steps_same} ({nsteps} steps)")
    for d in (da, db):
        rmtree_own(d)
    res["T1_identity"] = t1
    # T1b determinism of the fractional path at 48^3 / mesh 64
    d = os.path.join(TEST, "det48")
    rmtree_own(d); os.makedirs(d)
    rc = locked("t384_det48", [SIM, "determinism", "--n", "48", "--box", "20", "--seed", "1", "--out", d, "--a-final", "0.2"], d + ".out", timeout=1800)
    msg = open(os.path.join(d, "determinism.txt")).read().strip() if os.path.exists(os.path.join(d, "determinism.txt")) else None
    res["T1b_determinism48"] = dict(rc=rc, result=msg, pass_=rc == 0 and bool(msg) and " 0 different" in msg)
    log(f"T1b determinism 48^3/mesh 64: rc={rc} {msg}")
    rmtree_own(d)
    return t1["pass_"] and res["T1b_determinism48"]["pass_"]


def t2_force(res):
    t2, rows = {}, {}
    for n in (384, 256):
        out = os.path.join(TEST, f"force_n{n}_L40.csv")
        for ext in (".csv", ".txt", ".out"):
            if os.path.exists(out[:-4] + ext):
                os.remove(out[:-4] + ext)
        rc = locked(f"t384_force_{n}", [SIM, "forcetest", "--n", str(n), "--box", "40", "--pairs", "400", "--out", out], out[:-4] + ".out", timeout=1800)
        txt = open(out[:-4] + ".txt").read() if os.path.exists(out[:-4] + ".txt") else ""
        bins = {}
        for x in txt.splitlines():
            m = re.match(r"\s*\[\s*([\d.]+),\s*([\d.]+)\)\s+(\d+)\s+([\d.eE+-]+|nan|inf)\s+([\d.eE+-]+|nan|inf)", x, re.IGNORECASE)
            if m:
                bins[f"{float(m.group(1)):g}-{float(m.group(2)):g}"] = dict(n=int(m.group(3)), rms=float(m.group(4)), max=float(m.group(5)))
        t2[f"n{n}"] = dict(rc=rc, bins=bins, all=next((x.strip() for x in txt.splitlines() if x.strip().startswith("all:")), None))
        rows[n] = list(csv.DictReader(open(out))) if os.path.exists(out) else []
        log(f"T2 n={n}: rc={rc} {t2[f'n{n}']['all']}")
    ok = t2["n384"]["rc"] == 0 and t2["n256"]["rc"] == 0 and len(rows[384]) == len(rows[256]) > 0
    # fail closed: both runs must report the same, non-empty bin set (r < 0.5 cell bins included), every value finite
    b384, b256 = t2["n384"]["bins"], t2["n256"]["bins"]
    ok &= bool(b384) and set(b384) == set(b256)
    per_bin = {}
    for k, b in b384.items():
        ref = b256.get(k)
        good = (ref is not None and all(np.isfinite([b["rms"], b["max"], ref["rms"], ref["max"]]))
                and b["rms"] <= 1.2 * ref["rms"] + 1e-4 and b["max"] <= 1.5 * ref["max"] + 1e-4)
        per_bin[k] = good
        ok &= good
    for n in (384, 256):                                           # every pair row (all r) must be finite
        ok &= bool(rows[n]) and all(np.isfinite(float(r["rel_err_vec"])) for r in rows[n])
    # absolute Ewald accuracy of the 384 (interlaced TSC) force for r >= 0.5 cells (M3: the 384 and 256 kernels now
    # differ by design, so the old pair-by-pair identity test no longer applies; the pairwise differences are reported)
    if rows[384] and len(rows[384]) == len(rows[256]):
        e = [float(a["rel_err_vec"]) for a in rows[384] if float(a["r_over_cell"]) >= 0.5]
        t2["n384_abs_rms_r_ge_0.5cell"] = float(np.sqrt(np.mean(np.square(e)))) if e else None
        t2["n384_abs_max_r_ge_0.5cell"] = max(e) if e else None
        d = [abs(float(a["rel_err_vec"]) - float(b["rel_err_vec"])) for a, b in zip(rows[384], rows[256]) if float(a["r_over_cell"]) >= 0.5]
        t2["pairwise_median_abs_diff_r_ge_0.5cell_info"] = float(np.median(d)) if d else None
        ok &= bool(e) and all(np.isfinite(e)) and t2["n384_abs_rms_r_ge_0.5cell"] <= 3e-3 and max(e) <= 1e-2
    t2["per_bin_ok"] = per_bin
    t2["pass_"] = bool(ok)
    res["T2_force"] = t2
    return t2["pass_"]


def t3_growth(res):
    t3 = {}
    d384, d256 = os.path.join(TEST, "grow384"), os.path.join(TEST, "grow256")
    for d in (d384, d256):
        rmtree_own(d); os.makedirs(d)
    base = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()[0])
    peak = [0]

    def sample():
        try:
            v = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()[0])
            peak[0] = max(peak[0], v)
        except Exception:
            pass
    t0 = time.time()
    rc = locked("t384_grow384", [SIM, "run", "--n", "384", "--box", "40", "--seed", "42", "--mhm", "0", "--a-final", "0.1", "--snaps", "0.1",
                                 "--out", d384, "--min-free-gb", str(SIM_MIN_FREE_GB), "--max-backlog-gb", "100"], d384 + ".out", watch=sample, timeout=2400)
    t3.update(rc384=rc, wall384=time.time() - t0, gpu_mem_before_MiB=base, gpu_mem_peak_MiB=peak[0])
    rc2 = locked("t384_grow256", [SIM_PROD, "run", "--n", "256", "--box", "40", "--seed", "42", "--mhm", "0", "--a-final", "0.1", "--snaps", "0.1",
                                  "--out", d256, "--min-free-gb", str(SIM_MIN_FREE_GB), "--max-backlog-gb", "100"], d256 + ".out", timeout=1800)
    t3["rc256"] = rc2
    runlog = open(os.path.join(d384, "run.log")).read() if os.path.exists(os.path.join(d384, "run.log")) else ""
    t3["mesh_line"] = next((x for x in runlog.splitlines() if x.startswith("mesh ")), None)
    t3["done_line"] = next((x for x in runlog.splitlines() if x.startswith("done:")), None)
    mesh_ok = bool(t3["mesh_line"]) and t3["mesh_line"].startswith("mesh 512^3") and "chain_n=81" in t3["mesh_line"]
    st = list(csv.DictReader(open(os.path.join(d384, "steps.csv")))) if os.path.exists(os.path.join(d384, "steps.csv")) else []
    if st:
        w = np.array([float(r["wall_s"]) for r in st]); pp = np.array([float(r["pp_force_s"]) for r in st])
        t3.update(n_steps=len(st), step_s_median=float(np.median(w)), pp_s_median=float(np.median(pp)), a_end=float(st[-1]["a"]))
    ok = rc == 0 and rc2 == 0 and mesh_ok
    p384, p256 = os.path.join(d384, "pk_a0.1000.csv"), os.path.join(d256, "pk_a0.1000.csv")
    if ok and os.path.exists(p384) and os.path.exists(p256):
        k1, a1, l1 = read_pk(p384); k2, a2, _ = read_pk(p256)
        m = min(len(k1), len(k2))
        r = a1[:m] / a2[:m]; k = k1[:m]
        t3["pk_ratio"] = [[float(x), float(y)] for x, y in zip(k, r)]
        dev1, dev2 = float(np.abs(r[k <= 1.0] - 1).max()), float(np.abs(r[k <= 2.0] - 1).max())
        sel = (k > 2.0) & (k <= 15.0)
        rr = r[sel]
        spike = float(max(abs(rr[i] / np.median(rr[max(i - 2, 0):i + 3]) - 1) for i in range(len(rr)))) if len(rr) >= 3 else None
        t3.update(max_dev_k_le_1=dev1, max_dev_k_le_2=dev2, crossover_ratio_range=[float(rr.min()), float(rr.max())] if len(rr) else None,
                  crossover_max_spike=spike)
        # fail closed: a missing crossover range (spike None) or any non-finite value fails
        ok &= (np.isfinite(dev1) and np.isfinite(dev2) and dev1 < 0.005 and dev2 < 0.01
               and spike is not None and np.isfinite(spike) and spike < 0.03)
        # axial modes, amplitude and phase (CPU, no lock)
        mo = os.path.join(TEST, "modes_384_vs_256.txt")
        rcm = cpu([SIM, "modes", "--snap", os.path.join(d256, "snap_a0.1000.bin"), "--snap2", os.path.join(d384, "snap_a0.1000.bin"), "--mesh", "256"], mo)
        ax = {}
        for x in open(mo).read().splitlines():
            m_ = re.match(r"\((\d),(\d),(\d)\) \|m\|\^2=(\d+) \|ratio\|=([\d.]+) phase=([+-][\d.]+)", x)
            if m_ and int(m_.group(4)) in (1, 4) and sorted(int(m_.group(i)) for i in (1, 2, 3))[:2] == [0, 0]:
                ax[f"({m_.group(1)},{m_.group(2)},{m_.group(3)})"] = dict(ratio=float(m_.group(5)), phase=float(m_.group(6)))
        t3["axial_modes"] = ax
        ax_ok = rcm == 0 and len(ax) == 6 and all(abs(v["ratio"] - 1) < 2e-3 and abs(v["phase"]) < 2e-3 for v in ax.values())
        t3["axial_ok"] = ax_ok
        ok &= ax_ok
    else:
        ok = False
    t3["pass_"] = bool(ok)
    res["T3_growth"] = t3
    log(f"T3: rc {rc}/{rc2}, {t3.get('mesh_line')}, peak GPU {peak[0]} MiB (before {base}), median step {t3.get('step_s_median')} s, "
        f"P384/P256 max dev k<=1 {t3.get('max_dev_k_le_1')}, k<=2 {t3.get('max_dev_k_le_2')}, crossover {t3.get('crossover_ratio_range')} "
        f"spike {t3.get('crossover_max_spike')}, axial {t3.get('axial_modes')}")
    # keep both a = 0.1 snapshots for T4's CDM beatcheck (T4 deletes them)
    return t3["pass_"]


def beat_parse(txt):
    fam, shell = {}, None
    for x in txt.splitlines():
        m = re.search(r"  (.+?): k = ([\d.]+) h/Mpc, (\d+) family modes mean P ([\d.eE+-]+|nan|inf), shell median ([\d.eE+-]+|nan|inf) .* "
                      r"family/median = ([\d.eE+-]+|inf|nan)", x, re.IGNORECASE)   # NaN / inf parse, then fail the finite checks
        if m:
            fam[m.group(1)] = dict(k=float(m.group(2)), n=int(m.group(3)), P_family=float(m.group(4)), P_shell_median=float(m.group(5)),
                                   delta_family=float(np.sqrt(float(m.group(4)))), ratio=float(m.group(6)))
        m = re.search(r"SHELL .*: k = ([\d.]+) h/Mpc, (\d+) modes, mean deconvolved P ([\d.e+-]+)", x)
        if m:
            shell = dict(k=float(m.group(1)), n=int(m.group(2)), P_mean=float(m.group(3)))
    return fam, shell


def t4_beat(res):
    """4/3 beat: bare-lattice force; beat-family and k_beat-shell power of WDM 3000 (and CDM) at 384^3 against the
    beat-free 256^3/L40 runs of the same phases (measured on mesh 384 resp. 512, where neither lattice aliases to
    k_beat = 20.1 h/Mpc)."""
    t4 = {}
    for n in (384, 256):
        out = os.path.join(TEST, f"latticeforce_n{n}.txt")
        if os.path.exists(out):
            os.remove(out)
        rc = locked(f"t384_latticeforce_{n}", [SIM, "latticeforce", "--n", str(n), "--box", "40", "--seed", "42",
                                                "--mhm", f"{10125.0 if n == 384 else 3000.0:g}", "--out", out], out + ".log", timeout=1800)
        t4[f"latticeforce_n{n}"] = dict(rc=rc, report=open(out).read() if os.path.exists(out) else None)
        log(f"T4 latticeforce n={n}: rc={rc}\n" + (t4[f"latticeforce_n{n}"]["report"] or ""))
    runs = {}
    for n, exe, mhm in ((384, SIM, "10125"), (256, SIM_PROD, "3000")):
        d = os.path.join(TEST, f"beat_w3000_n{n}")
        rmtree_own(d); os.makedirs(d)
        rc = locked(f"t384_beat_w3000_n{n}", [exe, "run", "--n", str(n), "--box", "40", "--seed", "42", "--mhm", mhm, "--a-final", "0.15",
                                              "--snaps", "0.02,0.1,0.15", "--out", d, "--min-free-gb", str(SIM_MIN_FREE_GB),
                                              "--max-backlog-gb", "100"], d + ".out", timeout=3000)
        t4[f"rc_wdm_run_n{n}"] = rc
        runs[n] = d
    snaps = [("wdm3000_a0.02", "snap_a0.0200.bin", "beat_w3000"), ("wdm3000_a0.1", "snap_a0.1000.bin", "beat_w3000"),
             ("wdm3000_a0.15", "snap_a0.1500.bin", "beat_w3000"), ("cdm_a0.1", "snap_a0.1000.bin", "grow")]
    for lab, f, kind in snaps:
        row = {}
        for n, mesh in ((384, 384), (256, 512)):
            snap = os.path.join(runs[n] if kind == "beat_w3000" else os.path.join(TEST, f"grow{n}"), f)
            if not os.path.exists(snap):
                row[f"n{n}"] = None
                continue
            out = os.path.join(TEST, f"beat_{lab}_n{n}.txt")
            for f_old in (out, out + ".log"):                    # never parse a stale report from an earlier validate
                if os.path.exists(f_old):
                    os.remove(f_old)
            rcb = cpu([SIM, "beatcheck", "--snap", snap, "--mesh", str(mesh), "--beat", "128", "--out", out], out + ".log")
            fam, shell = beat_parse(open(out).read() if os.path.exists(out) else "")
            row[f"n{n}"] = dict(rc=rcb, mesh=mesh, families=fam, shell=shell)
        if row.get("n384") and row.get("n256") and row["n384"]["shell"] and row["n256"]["shell"]:
            row["shell_ratio_384_over_256"] = row["n384"]["shell"]["P_mean"] / max(row["n256"]["shell"]["P_mean"], 1e-300)
        t4[lab] = row
        log(f"T4 beatcheck {lab}: shell P 384/256 = {row.get('shell_ratio_384_over_256')}; 384 families "
            + "; ".join(f"{k}: |delta| {v['delta_family']:.2e} fam/med {v['ratio']:.2f}" for k, v in ((row.get('n384') or {}).get('families') or {}).items())
            + "; 256 families " + "; ".join(f"{k}: fam/med {v['ratio']:.2f}" for k, v in ((row.get('n256') or {}).get('families') or {}).items()))
    flag = any(t4[f"rc_wdm_run_n{n}"] != 0 for n in (384, 256))
    # (i) bare-lattice force and displaced-IC beat gate (fail closed: every value must parse and be finite)
    fin = lambda v: v is not None and bool(np.isfinite(v))
    lf = {}
    for n in (384, 256):
        txt = t4[f"latticeforce_n{n}"]["report"] or ""
        m1 = re.search(r"pm_scheme=(\w+)", txt)
        num = r"([\d.eE+-]+|nan|inf)"                                                    # Rust prints NaN / inf
        m2 = re.search(r"unperturbed lattice \|g\|: rms " + num + " = " + num + r" G m/lat\^2", txt, re.IGNORECASE)
        m3 = [float(v) for v in re.findall(r"beat / IC rms = " + num, txt, re.IGNORECASE)]
        m4 = re.search(r"IC_BEAT_GATE CDM cap/ctl " + num + r" \(<= [\d.]+\) -> (PASS|FAIL)", txt, re.IGNORECASE)
        lf[n] = dict(rc=t4[f"latticeforce_n{n}"]["rc"], scheme=m1.group(1) if m1 else None,
                     g_rms_code=float(m2.group(1)) if m2 else None, g_rms_gm_lat2=float(m2.group(2)) if m2 else None,
                     # CDM and WDM lines both required and both finite (max() would drop a trailing NaN): else NaN -> fails
                     beat_over_ic=max(m3) if len(m3) == 2 and all(np.isfinite(m3)) else float("nan"),
                     ic_cap_cdm=float(m4.group(1)) if m4 else None, ic_gate=m4.group(2) if m4 else None)
    l384, l256 = lf[384], lf[256]
    lat_ok = (l384["rc"] == 0 and l384["scheme"] == BEAT_GATE["scheme"]
              and fin(l384["g_rms_gm_lat2"]) and l384["g_rms_gm_lat2"] <= BEAT_GATE["lattice_g"]
              and fin(l384["beat_over_ic"]) and l384["beat_over_ic"] <= BEAT_GATE["beat_over_ic"]
              and fin(l384["ic_cap_cdm"]) and l384["ic_cap_cdm"] <= BEAT_GATE["ic_cap"] and l384["ic_gate"] == "PASS"
              and l256["rc"] == 0 and l256["scheme"] == "cic" and fin(l256["g_rms_gm_lat2"]) and l256["g_rms_gm_lat2"] <= 1e-4)
    t4["lattice_gate"] = dict(n384=l384, n256=l256, limits=BEAT_GATE, pass_=bool(lat_ok))
    log(f"T4 lattice gate: 384 {l384['scheme']} rms|g| {l384['g_rms_gm_lat2']} G m/lat^2 (<= {BEAT_GATE['lattice_g']}), "
        f"beat/IC {l384['beat_over_ic']} (<= {BEAT_GATE['beat_over_ic']}), CDM IC cap/ctl {l384['ic_cap_cdm']} (<= {BEAT_GATE['ic_cap']}); "
        f"256 {l256['scheme']} rms {l256['g_rms_gm_lat2']} -> {'PASS' if lat_ok else 'FAIL'}")
    if not lat_ok:
        flag = True
    # (ii) beat families and k_beat shell (fail closed: rc, missing families, nan / inf)
    for lab in ("wdm3000_a0.1", "wdm3000_a0.15", "cdm_a0.1"):
        row = t4.get(lab) or {}
        n384, n256 = row.get("n384") or {}, row.get("n256") or {}
        sr = row.get("shell_ratio_384_over_256")
        if n384.get("rc") != 0 or n256.get("rc") != 0 or not fin(sr) or sr > BEAT_FLAG["shell_ratio"]:
            flag = True
        f384, f256 = n384.get("families") or {}, n256.get("families") or {}
        for k in FAMILIES:
            v, r256 = f384.get(k), (f256.get(k) or {}).get("ratio")
            if v is None or not fin(v["ratio"]) or not fin(r256) or v["ratio"] > BEAT_FLAG["family_ratio"] * max(1.0, r256):
                flag = True
    t4["beat_flag"] = bool(flag)
    t4["flag_rule"] = (f"GATING: bare-lattice / IC-cap gate failed, or at WDM 3000 a = 0.1 / 0.15 or CDM a = 0.1 a beatcheck rc != 0, "
                       f"a missing or non-finite family or shell value, k_beat-shell power 384/256 > {BEAT_FLAG['shell_ratio']}, a 384 "
                       f"beat family > {BEAT_FLAG['family_ratio']} x its shell median (and x the 256 value), or a failed run")
    res["T4_beat"] = t4
    for d in list(runs.values()) + [os.path.join(TEST, "grow384"), os.path.join(TEST, "grow256")]:
        rmtree_own(d)
    return not flag                # gating since the beat remedy: a flag fails validate (no VALIDATED.json, no run)


def validate():
    os.makedirs(TEST, exist_ok=True)
    for p in (VALID, VALID.replace(".json", "_FAILED.json")):
        if os.path.exists(p):
            os.remove(p)                                         # a stale pass never survives a new validation
    check_disk("test", "validate")
    res = dict(sim=SIM, sim_sha=sha(SIM), prod_sha=sha(SIM_PROD), started=f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
               beat_remedy="v3 (remedy b): fractional-path PM = 2-grid interlaced TSC (offsets 0.25/0.75), r_s 1.25 cells; T4 gating")
    passes = {}
    for nm, fn in (("T0", t0_meshcheck), ("T1", t1_identity), ("T2", t2_force), ("T3", t3_growth), ("T4", t4_beat)):
        try:
            passes[nm] = bool(fn(res))
        except Stop:
            raise
        except Exception as e:                                    # a crashed test is a failed test
            import traceback
            res[f"{nm}_error"] = "".join(traceback.format_exception(e))[-3000:]
            passes[nm] = False
            log(f"{nm} raised: {e}")
    res["passes"] = passes
    res["pass"] = all(passes.values())
    if res["sim_sha"] != sha(SIM):
        res["pass"] = False; res["note"] = "binary changed during validation"
    atomic_json(N.jsonable(res), VALID if res["pass"] else VALID.replace(".json", "_FAILED.json"))
    log(f"VALIDATE {'PASS' if res['pass'] else 'FAIL'} {passes}; beat flag {res.get('T4_beat', {}).get('beat_flag')}")
    return res["pass"]


# ----------------------------------------------------------------------------- one simulation + streamed finder
def sim(model, step):
    S, F, P = snap_dir(model), finder_dir(model), os.path.join(R3, name(model))
    complete = os.path.exists(os.path.join(S, "COMPLETE")) and os.path.exists(os.path.join(S, "snap_a1.0000.bin"))
    if complete and os.path.exists(os.path.join(F, "FINDER_DONE.json")):
        return
    if complete:
        stop(f"{step}: {name(model)} finished (COMPLETE, a = 1 snapshot) but the finder did not (no FINDER_DONE.json); "
             f"inspect {P}\\finder_watch.log -- not deleting a finished run. Rerun the finder by hand "
             f"(subfind3d.exe watch --snap-dir {S} --out {F} --keep 1.0), then resume.")
    if os.path.exists(S) and (running("cosmo3d_384.exe") or running("subfind3d.exe")):
        stop(f"{step}: partial {S} exists while cosmo3d_384.exe / subfind3d.exe runs; not touching it")
    if os.path.exists(S):
        log(f"{step}: removing partial (unfinished) {S}")
        shutil.rmtree(S)
    os.makedirs(S); os.makedirs(P, exist_ok=True)
    check_disk("sim", step)
    t0 = time.time()                                   # includes the lock wait
    lock_acquire(name(model))
    sp = fp = fl = so = se = None
    try:
        log(f"{step}: lock taken; {name(model)} M_hm(ref128) {MODELS[model]} = --mhm {NHM_OWN.get(model, 0.0):g} own particles")
        fl = open(os.path.join(P, "finder_watch.log"), "w")
        fp = subprocess.Popen([FINDER, "watch", "--snap-dir", S, "--out", F, "--keep", "1.0"], stdout=fl, stderr=subprocess.STDOUT)
        so, se = open(os.path.join(P, "stdout.txt"), "w"), open(os.path.join(P, "stderr.txt"), "w")
        cmd = [SIM, "run", "--n", str(N_SIDE), "--box", str(BOX), "--seed", str(SEED), "--mhm", f"{NHM_OWN.get(model, 0.0):g}",
               "--out", S.replace("\\", "/"), "--products", P.replace("\\", "/"), "--min-free-gb", str(SIM_MIN_FREE_GB)]
        sp = subprocess.Popen(cmd, stdout=so, stderr=se, env=clean_env())
        while sp.poll() is None:
            if not floors_ok():
                kill_wait(sp); kill_wait(fp)
                stop(f"{step}: floor broken while {name(model)} ran (C {free('C') / 1e9:.3f}, D {free('D') / 1e9:.3f}); sim and finder killed")
            if fp.poll() is not None:                  # a dead finder would leave the sim waiting on its backlog forever
                kill_wait(sp)
                stop(f"{step}: finder exited (rc={fp.returncode}) while {name(model)} ran; sim killed (see finder_watch.log)")
            time.sleep(POLL)
        rc = sp.returncode
    except BaseException:
        kill_wait(fp)
        raise
    finally:
        kill_wait(sp)                                  # the GPU child is gone before the lock is released
        for f in (so, se):
            if f:
                f.close()
        lock_release()
    log(f"{step}: sim exited rc={rc} after {(time.time() - t0) / 3600:.2f} h incl. lock wait; lock released")
    try:
        if rc != 0 or not os.path.exists(os.path.join(S, "COMPLETE")):
            kill_wait(fp)
            stop(f"{step}: simulation {name(model)} failed (rc={rc}); see {P}\\stderr.txt")
        tf = time.time()
        while fp.poll() is None:
            if not floors_ok():
                kill_wait(fp)
                stop(f"{step}: floor broken while the finder of {name(model)} ran; finder killed")
            if time.time() - tf > 3 * 3600:
                kill_wait(fp)
                stop(f"{step}: finder for {name(model)} did not finish within 3 h after the sim")
            time.sleep(POLL)
    finally:
        kill_wait(fp)
        fl.close()
    if not os.path.exists(os.path.join(F, "FINDER_DONE.json")):
        stop(f"{step}: finder for {name(model)} exited without FINDER_DONE.json (rc={fp.returncode})")
    meta = json.load(open(os.path.join(S, "run_meta.json")))
    with open(RUNS, "a", encoding="utf-8") as f:
        f.write(f"| {name(model)} | {SEED} | {N_SIDE}^3 | {BOX} | {meta['m_p']:e} | {meta['m_hm_mp']} | {meta['steps']} | {meta['wall_s']:.2f} | "
                f"{sha(SIM, 16)} | rc={rc}, {datetime.datetime.fromtimestamp(t0):%m-%d %H:%M}..{datetime.datetime.now():%H:%M} incl. lock wait; "
                f"cosmo3d_384 (mesh {meta['mesh']} = 4/3 n, r_s {meta['r_s']:.5f}), M_hm ref128 {MODELS[model]}; snapshots/finder in {RD} |\n")
    log(f"{step}: {name(model)} done: {meta['steps']} steps, sim wall {meta['wall_s'] / 3600:.2f} h, mesh {meta['mesh']}; finder done")


# ----------------------------------------------------------------------------- native n_min
def nmin_pair(model, nmin, step):
    label = f"n384L40_n{nmin}_{model}"
    if json_ok(os.path.join(OUT, f"nmin_{label}.json"), "gmean"):
        return
    check_disk("nmin", f"{step}|n{nmin}")
    outs = {}
    for m in ("cdm", model):
        sd = os.path.join(NMIN_D, "snaps", name(m))
        os.makedirs(sd, exist_ok=True)
        for f in ("snap_a1.0000.bin", "snap_a1.0000.json", "snap_a1.0000.done"):
            dst = os.path.join(sd, f)
            if not os.path.exists(dst):
                os.link(os.path.join(snap_dir(m), f), dst)          # hard link on D:, no extra disk
        out = os.path.join(NMIN_D, f"n{nmin}", name(m), "finder")
        if not os.path.exists(os.path.join(out, "FINDER_DONE.json")):
            shutil.rmtree(out, ignore_errors=True)
            t0 = time.time()
            with open(os.path.join(NMIN_D, f"n{nmin}_{name(m)}.err"), "w") as err:
                p = subprocess.Popen([FINDER_NMIN, "watch", "--snap-dir", sd, "--out", out, "--keep", "1.0", "--no-delete", "--final-a", "1.0",
                                      "--idle-timeout", "5", "--nmin", str(nmin)], stdout=subprocess.DEVNULL, stderr=err)
                try:
                    while p.poll() is None:
                        if not floors_ok():
                            kill_wait(p)
                            stop(f"{step}: floor broken during the n_min {nmin} finder of {name(m)}; killed")
                        time.sleep(POLL)
                finally:
                    kill_wait(p)
            if p.returncode != 0 or not os.path.exists(os.path.join(out, "FINDER_DONE.json")):
                stop(f"{step}: n_min {nmin} finder of {name(m)} failed (rc={p.returncode})")
            log(f"  n_min {nmin} finder {name(m)}: {time.time() - t0:.0f} s")
        outs[m] = out
    mt = N.analyse_nmin(outs["cdm"], outs[model], nmin, label, OUT)
    log(f"  nmin_{label}: pairs {mt['n_pairs']} median {mt['median']:.4f} mean {mt['gmean']:.4f}")
    shutil.rmtree(os.path.join(NMIN_D, f"n{nmin}"), ignore_errors=True)


def ana(model, step):
    label = f"{model}_n384L40"
    if not L.pair_done(OUT, label):
        check_disk("ana", step)
        s = L.analyse_pair(finder_dir("cdm"), snap_dir("cdm"), finder_dir(model), snap_dir(model), model, label, OUT)
        e = s["field"]["excl_over_fof"]
        log(f"  pair {label}: {s['n_pairs']} pairs, excl/FoF median {e['ratio']:.4f} mean {e['gmean']:.4f}; aperture mean "
            + ", ".join(f"{k[3:]} {v['mean']:.4f}" for k, v in s["aperture"].items() if k.startswith("ap_clip") or k == "ap_whole")
            + f"; 256^3/L40 partner {s.get('p256')}")
    if not json_ok(os.path.join(OUT, f"sats_{label}.json")):
        check_disk("ana", step)
        t = N.analyse_sats(finder_dir("cdm"), snap_dir("cdm"), finder_dir(model), snap_dir(model), label, OUT)
        if "ID" in t:
            log(f"  sats {label}: ID surviving-both {t['ID']['n_surviving_both']}, retained bound {t['ID']['bound'].get('median')}, "
                f"rJ {t['ID']['rJ'].get('median')}, rJbg {t['ID']['rJbg'].get('median')}; Table 7 retained (ID) {t['table7_retained_ids_only'].get('ratio')} "
                f"n {t['table7_retained_ids_only'].get('n')}")
    if not json_ok(os.path.join(OUT, f"nmin_n384L40_n20_{model}.json"), "gmean"):
        N.analyse_nmin(finder_dir("cdm"), finder_dir(model), 20, f"n384L40_n20_{model}", OUT)
    for nmin in NMIN[model]:
        nmin_pair(model, nmin, step)
    shutil.rmtree(NMIN_D, ignore_errors=True)          # hard links and n_min outputs (ours) only


def summary():
    """Compact summary: per model, 384^3 vs 256^3/L40 (all pairs and the same haloes), depth, native n_min, satellites."""
    def cm(groups):
        g = [x for x in groups if len(x[0])]
        if not g:
            return None
        r = es.combined_median(g, None, 2000)
        return {k: r.get(k) for k in ("n", "ratio", "lo", "hi", "gmean", "gmean_lo", "gmean_hi")}
    res = dict(config=dict(n=N_SIDE, box=BOX, seed=SEED, mesh=512, mp_ratio_to_ref128=MP_RATIO, nhm_own=NHM_OWN, nmin=NMIN))
    for model in ("wdm3000", "wdm300", "wdm1000"):
        label = f"{model}_n384L40"
        if not L.pair_done(OUT, label):
            continue
        s = json.load(open(os.path.join(OUT, f"pair_{label}.json")))
        h = dict(np.load(os.path.join(OUT, f"halos_{label}.npz")))
        k = np.isfinite(h["lr_excl_over_fof"]) & np.isfinite(h["p256_lr_excl_over_fof"])
        r = dict(n_pairs=s["n_pairs"], excl_over_fof=s["field"]["excl_over_fof"], m200c_over_fof=s["field"]["m200c_over_fof"],
                 depth15=s["depth"].get("depth_R15"), depth5=s["depth"].get("depth_R5"), aperture=s["aperture"], p256=s.get("p256"),
                 same_haloes=dict(n=int(k.sum()), r384=cm([(h["lr_excl_over_fof"][k], h["units"][k], None)]),
                                  r256=cm([(h["p256_lr_excl_over_fof"][k], h["units"][k], None)]),
                                  r384_over_r256=cm([(h["lr_excl_over_fof"][k] - h["p256_lr_excl_over_fof"][k], h["units"][k], None)])))
        for f in glob.glob(os.path.join(OUT, f"nmin_n384L40_n*_{model}.json")):
            if json_ok(f, "gmean"):
                m = json.load(open(f)); r[f"native_n{m['nmin']}"] = dict(n=m["n_pairs"], median=m["median"], mean=m["gmean"], depth=m["mhm"] / m["nmin"])
        t = os.path.join(OUT, f"sats_{label}.json")
        if json_ok(t):
            r["sats"] = json.load(open(t))
        res[model] = r
    atomic_json(N.jsonable(res), os.path.join(OUT, "n384_L40_v52.json"))
    return res


def run(skip_1000):
    if not json_ok(VALID, "sim_sha"):
        stop(f"{VALID} missing: run `python pipeline_n384_L40.py validate` first (it must pass)")
    v = json.load(open(VALID))
    if v.get("sim_sha") != sha(SIM) or not v.get("pass"):
        stop(f"{VALID} does not match the current {SIM} (sha256) or did not pass; re-run validate")
    if v.get("T4_beat", {}).get("beat_flag") is not False:          # T4 gates validate; belt and braces
        stop("VALIDATED.json has no clean T4 beat gate; re-run validate")
    steps = [("sim_cdm", lambda: sim("cdm", "sim_cdm")), ("sim_w3000", lambda: sim("wdm3000", "sim_w3000")),
             ("ana_w3000", lambda: ana("wdm3000", "ana_w3000")), ("sim_w300", lambda: sim("wdm300", "sim_w300")),
             ("ana_w300", lambda: ana("wdm300", "ana_w300"))]
    if not skip_1000:
        steps += [("sim_w1000", lambda: sim("wdm1000", "sim_w1000")), ("ana_w1000", lambda: ana("wdm1000", "ana_w1000"))]
    for st, fn in steps:
        if done(st):
            continue
        log(f"== {st} start (C {free('C') / 1e9:.3f} GB, D {free('D') / 1e9:.3f} GB)")
        fn()
        mark(st, dict(c_free=free("C"), d_free=free("D")))
        log(f"== {st} done (C {free('C') / 1e9:.3f} GB, D {free('D') / 1e9:.3f} GB)")
        summary()
    summary()
    log("PIPELINE_DONE (summary in n384_L40_v52.json; a = 1 snapshots kept in D:\\cosmo-runs-384 for AHF)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("validate", "run", "summary"))
    ap.add_argument("--skip-1000", action="store_true")
    a = ap.parse_args()
    os.makedirs(STATE, exist_ok=True); os.makedirs(RD, exist_ok=True)
    try:
        if a.cmd == "validate":
            sys.exit(0 if validate() else 1)
        elif a.cmd == "run":
            log(f"pipeline start (C {free('C') / 1e9:.3f} GB, D {free('D') / 1e9:.3f} GB); n_min {NMIN}")
            run(a.skip_1000)
        else:
            print(json.dumps(summary(), indent=1)[:4000])
    except Stop:
        sys.exit(3)
    finally:
        lock_release()                                 # no-op unless this process still holds its own token


if __name__ == "__main__":
    main()
