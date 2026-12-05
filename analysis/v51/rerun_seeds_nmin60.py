#!/usr/bin/env python
r"""v5.1 (referee R4 MI2): re-run the FROZEN 2D subfind binary at a = 1 on the 3072^2 seeds 2-11
with n_min = 60 (native depth N_hm / n_min = 12.5 for the N_hm = 750 model) and, for a like-for-like
comparison, with the production n_min = 20 (a = 1 only, same matching path as the n_min = 60 run).

Read-only on the run directories: each shadow model directory under --out holds a copy of meta.json
whose snapshot list points at the original snap_a1.000.bin.

    python -I rerun_seeds_nmin60.py [--seeds D:\cosmo-runs\experiments\exp-v4-seeds]
                                    [--out D:\cosmo-runs\analysis_v5_work\rerun2d_seeds]
"""
import argparse, json, os, shutil, subprocess, sys, time

VARIANTS = {"nmin_20": (["--nmin", "20"], ["cdm", "wdm_khm0.54", "wdm_khm0.31"]),
            "nmin_60": (["--nmin", "60"], ["cdm", "wdm_khm0.31"])}


def free_gb(p):
    return shutil.disk_usage(p).free / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=r"D:\cosmo-runs\experiments\exp-v4-seeds")
    ap.add_argument("--exe", default=r"D:\cosmo-runs\experiments\exp-v4\bin\subfind.exe")
    ap.add_argument("--out", default=r"D:\cosmo-runs\analysis_v5_work\rerun2d_seeds")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for s in range(2, 12):
        for v, (args, models) in VARIANTS.items():
            for m in models:
                src = os.path.join(a.seeds, f"seed{s}", m)
                dst = os.path.join(a.out, v, f"seed{s}", m)
                if os.path.isfile(os.path.join(dst, "subhalos", "subfind_meta.json")):
                    continue
                if free_gb(a.out) < 2.3 or free_gb("C:\\") < 15.2:
                    print("disk floor reached (D < 2.3 GB or C < 15.2 GB); stop", flush=True)
                    return 1
                os.makedirs(dst, exist_ok=True)
                with open(os.path.join(src, "meta.json"), encoding="utf-8-sig") as f:
                    meta = json.load(f)
                meta["snapshots"] = [{"a": 1.0, "file": os.path.abspath(os.path.join(src, "snap_a1.000.bin"))}]
                meta["v51_rerun"] = dict(source=os.path.abspath(src), variant=v, args=args)
                with open(os.path.join(dst, "meta.json"), "w", encoding="utf-8") as f:
                    json.dump(meta, f, indent=1)
                cmd = [a.exe, dst, "--out", os.path.join(dst, "subhalos"), "--threads", str(a.threads), "--host-delta", "50"] + args
                t = time.time()
                with open(os.path.join(dst, "subfind_stdout.txt"), "w") as lo:
                    r = subprocess.run(cmd, stdout=lo, stderr=subprocess.STDOUT)
                print(time.strftime("%H:%M:%S"), s, v, m, "exit", r.returncode, f"{time.time() - t:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
