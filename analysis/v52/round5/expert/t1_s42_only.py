"""Seed-42-only 128^3 M_hm 3000 profile, for the like-for-like comparison with 256^3/L20 seed 42 (read-only)."""
import os, numpy as np
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "t1_aperture_profile.py")).read().split("res = {}")[0]
exec(src)
o = run_pair(os.path.join(R3, "cdm_s42"), "cdm_s42", os.path.join(R3, "wdm3000_s42"), "wdm3000_s42")
tot = o["whole"].mean()
for k in ["clip_0.5", "wsat_0.5", "clip_1.0", "wsat_1.0", "clip_1.5", "clip_2.0", "whole"]:
    x = o[k]; print(f"{k:9s} median {np.exp(np.median(x)):.4f} mean {np.exp(x.mean()):.4f} share {x.mean()/tot:.2f}  n={len(x)}")
