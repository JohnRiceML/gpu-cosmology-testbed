#!/usr/bin/env python
r"""Re-run the FROZEN 2D subfind binary (exp-v4/bin/subfind.exe) on the stored a = 1 snapshot of
selected models with modified finder parameters (C2/C3 of the v5 action list).

The production snapshots before a = 1 were pruned, so each re-run sees only a = 1: it gives
a = 1 catalogues (hosts, subhaloes, tracer IDs) but no merger trees / M_peak.

For each (model, variant) a shadow model directory is made under --out with a copy of meta.json
whose snapshot list holds only the absolute path of the original snap_a1.000.bin (read-only).
Usage: python -I rerun_subfind_a1.py [--exp D:\cosmo-runs\experiments\exp-v4] [--out C:\cosmo-runs\analysis_v5\rerun2d]
"""
import argparse, json, os, shutil, subprocess, sys, time

VARIANTS = {  # name: extra subfind args
    "fesc_e": [],                      # reproduction of production (escape factor e)
    "fesc_1.5": ["--fesc", "1.5"],
    "fesc_5": ["--fesc", "5"],
    "nmin_10": ["--nmin", "10"],
    "nmin_40": ["--nmin", "40"],
}
MODELS = ["cdm", "wdm_khm0.99", "wdm_khm0.54", "wdm_khm0.31"]


def free_gb(p):
    return shutil.disk_usage(p).free / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default=r"D:\cosmo-runs\experiments\exp-v4")
    ap.add_argument("--out", default=r"D:\cosmo-runs\analysis_v5_work\rerun2d")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--models", default=",".join(MODELS))
    a = ap.parse_args()
    exe = os.path.join(a.exp, "bin", "subfind.exe")
    for v in a.variants.split(","):
        for m in a.models.split(","):
            src = os.path.join(a.exp, m)
            dst = os.path.join(a.out, v, m)
            if os.path.isfile(os.path.join(dst, "subhalos", "subfind_meta.json")):
                print("done already", dst, flush=True)
                continue
            if free_gb(a.out) < 2.6 or free_gb("C:\\") < 15.5:
                print("disk floor reached (D < 2.6 GB or C < 15.5 GB); stop", flush=True)
                return 1
            os.makedirs(dst, exist_ok=True)
            with open(os.path.join(src, "meta.json"), encoding="utf-8-sig") as f:
                meta = json.load(f)
            meta["snapshots"] = [{"a": 1.0, "file": os.path.abspath(os.path.join(src, "snap_a1.000.bin"))}]
            meta["v5_rerun"] = dict(source=os.path.abspath(src), variant=v, args=VARIANTS[v])
            with open(os.path.join(dst, "meta.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=1)
            cmd = [exe, dst, "--out", os.path.join(dst, "subhalos"), "--threads", str(a.threads), "--host-delta", "50"] + VARIANTS[v]  # production used host_overdensity 50 (binary default 200)
            t = time.time()
            with open(os.path.join(dst, "subfind_stdout.txt"), "w") as lo:
                r = subprocess.run(cmd, stdout=lo, stderr=subprocess.STDOUT)
            print(time.strftime("%H:%M:%S"), v, m, "exit", r.returncode, f"{time.time() - t:.0f} s", flush=True)
            # the per-snapshot tree/branch files of a one-snapshot run are not needed
    return 0


if __name__ == "__main__":
    sys.exit(main())
