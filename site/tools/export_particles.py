"""Subsample the a = 1 particles of the 128^3/L20 seed-42 CDM and WDM (M_hm = 3000 m_p) runs for
the site's WebGL view (visualisation only).

The same particle IDs are kept in both models (they share initial phases), so the page can morph
every point from its CDM to its WDM position. Writes site/assets/p3d.bin:

  header (32 bytes): magic "P3D2", u32 N, u32 N_phone, f32 box, u32 n_side, 3 x u32 reserved
  u16 pos_cdm[3N]   quantised x / box * 65536 (periodic)
  u16 pos_wdm[3N]
  u8  dens_cdm[N]   log10(1 + delta) of the particle's own model, (v + 0.5) / 3.5 * 255
  u8  dens_wdm[N]
  u8  role[N]       finder role at a = 1, bits 0-1 CDM, bits 2-3 WDM:
                    0 not in a FoF group, 1 in a group but unbound, 2 bound to the central, 3 bound to a satellite

The order is a random shuffle, so any prefix (N_phone for phones) is itself a uniform sample.

usage: python site/tools/export_particles.py [--n 200000] [--phone 80000]
"""
import argparse, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.dirname(HERE)
REPO = os.path.dirname(SITE)
sys.path.insert(0, os.path.join(REPO, "analysis", "v3d"))
sys.path.insert(0, os.path.join(REPO, "analysis", "v4"))
from v3dlib import io as io3  # noqa: E402

ROOT = r"C:\cosmo-runs\exp-3d"


def read_snap(p):
    raw = np.fromfile(p, dtype=np.uint8)
    assert bytes(raw[:8]) == b"COSMO3D1", p
    n_side = int(np.frombuffer(raw[12:16].tobytes(), "<u4")[0])
    box = float(np.frombuffer(raw[24:32].tobytes(), "<f8")[0])
    n = n_side ** 3
    ids = np.frombuffer(raw[128:128 + 4 * n].tobytes(), "<u4")
    pos = np.frombuffer(raw[128 + 4 * n:128 + 16 * n].tobytes(), "<f4").reshape(n, 3)
    out = np.empty((n, 3), np.float32)
    out[ids] = pos
    return out, box, n_side


def density(pos, box, ng):
    """CIC density contrast log10(1 + delta) on an ng^3 grid, read back at each particle (CIC)."""
    f = pos / box * ng - 0.5
    i0 = np.floor(f).astype(np.int64)
    d = f - i0
    g = np.zeros(ng ** 3)
    corners = [(ox, oy, oz) for ox in (0, 1) for oy in (0, 1) for oz in (0, 1)]
    for ox, oy, oz in corners:
        w = (d[:, 0] if ox else 1 - d[:, 0]) * (d[:, 1] if oy else 1 - d[:, 1]) * (d[:, 2] if oz else 1 - d[:, 2])
        idx = (((i0[:, 0] + ox) % ng) * ng + (i0[:, 1] + oy) % ng) * ng + (i0[:, 2] + oz) % ng
        g += np.bincount(idx, weights=w, minlength=ng ** 3)
    g *= ng ** 3 / len(pos)
    v = np.zeros(len(pos))
    for ox, oy, oz in corners:
        w = (d[:, 0] if ox else 1 - d[:, 0]) * (d[:, 1] if oy else 1 - d[:, 1]) * (d[:, 2] if oz else 1 - d[:, 2])
        idx = (((i0[:, 0] + ox) % ng) * ng + (i0[:, 1] + oy) % ng) * ng + (i0[:, 2] + oz) % ng
        v += w * g[idx]
    return np.log10(np.maximum(v, 1e-3))


def roles(run):
    R = io3.load(os.path.join(ROOT, run, "finder"), run)
    sub, grp = R.maps()
    role = np.zeros(len(sub), np.uint8)
    role[grp >= 0] = 1
    b = sub >= 0
    cen = R.s_cen[np.maximum(sub, 0)]
    role[b & cen] = 2
    role[b & ~cen] = 3
    return role


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--phone", type=int, default=80000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    pc, box, n_side = read_snap(os.path.join(ROOT, "cdm_s42", "snap_a1.0000.bin"))
    pw, box_w, _ = read_snap(os.path.join(ROOT, "wdm3000_s42", "snap_a1.0000.bin"))
    assert box == box_w
    ntot = len(pc)
    rng = np.random.default_rng(a.seed)
    sel = rng.permutation(ntot)[: a.n]
    dc = density(pc.astype(np.float64), box, 256)[sel]
    dw = density(pw.astype(np.float64), box, 256)[sel]
    q8 = lambda v: np.clip((v + 0.5) / 3.5 * 255, 0, 255).astype(np.uint8)
    rc, rw = roles("cdm_s42")[sel], roles("wdm3000_s42")[sel]
    q16 = lambda p: (np.floor((p[sel] / box) * 65536).astype(np.int64) % 65536).astype("<u2")
    hdr = np.zeros(32, np.uint8)
    hdr[:4] = np.frombuffer(b"P3D2", np.uint8)
    hdr[4:20] = np.frombuffer(np.array([a.n, a.phone], "<u4").tobytes() + np.array([box], "<f4").tobytes() + np.array([n_side], "<u4").tobytes(), np.uint8)
    p = os.path.join(SITE, "assets", "p3d.bin")
    with open(p, "wb") as f:
        f.write(hdr.tobytes())
        f.write(q16(pc).tobytes())
        f.write(q16(pw).tobytes())
        f.write(q8(dc).tobytes())
        f.write(q8(dw).tobytes())
        f.write((rc | (rw << 2)).astype(np.uint8).tobytes())
    for name, r in (("CDM", rc), ("WDM", rw)):
        print(name, "role fractions (field, unbound, central, satellite):", np.round(np.bincount(r, minlength=4) / len(r), 3))
    print(f"wrote {p} ({os.path.getsize(p) / 1e6:.2f} MB), N = {a.n} of {ntot}")


if __name__ == "__main__":
    main()
