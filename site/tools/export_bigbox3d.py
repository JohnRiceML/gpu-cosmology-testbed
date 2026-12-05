"""Subsample the 384^3 / L40 a = 1 particles (CDM and WDM M_hm 3000, seed 42) for the site's 3D fly-through.

Visualisation only. The same particle IDs are kept in both runs (shared initial phases), so the page can
morph every point from its cold to its warm position. Two files so phones can stop after the first:

  site/assets/bb/p384a.bin  first N_A particles     site/assets/bb/p384b.bin  the next N_B particles
  each: header (16 bytes) magic "P384", u32 n, f32 box, u32 reserved
        u16 pos_cdm[3n] (x / box * 65536), u16 pos_wdm[3n], u8 dens_cdm[n], u8 dens_wdm[n]
  dens = log10(1 + delta) from a 256^3 CIC grid of all 56.6 M particles of that run, (v + 0.5) / 4.0 * 255.

The sample is a uniform random draw of IDs, so either file is itself a uniform sample.

usage: python site/tools/export_bigbox3d.py [--na 220000] [--nb 380000]
"""
import argparse, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "assets", "bb")
SNAP = r"D:\cosmo-runs-384\{}_n384_L40\snap_a1.0000.bin"
NS, BOX = 384, 40.0
N = NS ** 3
NG = 256


def load(model):
    f = SNAP.format(model)
    ids = np.memmap(f, dtype="<u4", mode="r", offset=128, shape=(N,))
    pos = np.memmap(f, dtype="<f4", mode="r", offset=128 + 4 * N, shape=(N, 3))
    out = np.empty((N, 3), np.float32)
    out[np.asarray(ids)] = pos
    return out


def cic_index(p):
    f = p / BOX * NG - 0.5
    i0 = np.floor(f).astype(np.int64)
    return i0, f - i0


def density_at(pos, sample):
    g = np.zeros(NG ** 3)
    chunk = 8_000_000
    for s in range(0, N, chunk):
        i0, d = cic_index(pos[s:s + chunk])
        for ox in (0, 1):
            for oy in (0, 1):
                for oz in (0, 1):
                    w = (d[:, 0] if ox else 1 - d[:, 0]) * (d[:, 1] if oy else 1 - d[:, 1]) * (d[:, 2] if oz else 1 - d[:, 2])
                    idx = (((i0[:, 0] + ox) % NG) * NG + (i0[:, 1] + oy) % NG) * NG + (i0[:, 2] + oz) % NG
                    g += np.bincount(idx, weights=w, minlength=NG ** 3)
    g *= NG ** 3 / N
    i0, d = cic_index(pos[sample])
    v = np.zeros(len(sample))
    for ox in (0, 1):
        for oy in (0, 1):
            for oz in (0, 1):
                w = (d[:, 0] if ox else 1 - d[:, 0]) * (d[:, 1] if oy else 1 - d[:, 1]) * (d[:, 2] if oz else 1 - d[:, 2])
                idx = (((i0[:, 0] + ox) % NG) * NG + (i0[:, 1] + oy) % NG) * NG + (i0[:, 2] + oz) % NG
                v += w * g[idx]
    lv = np.log10(np.maximum(v, 1e-3))
    return np.clip(np.round((lv + 0.5) / 4.0 * 255), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--na", type=int, default=220000)
    ap.add_argument("--nb", type=int, default=380000)
    a = ap.parse_args()
    rng = np.random.default_rng(384)
    sample = rng.choice(N, a.na + a.nb, replace=False)
    q, dens = {}, {}
    for m in ("cdm", "wdm3000"):
        print("model", m, flush=True)
        pos = load(m)
        p = pos[sample] % BOX
        q[m] = np.minimum(np.round(p / BOX * 65536), 65535).astype("<u2")
        dens[m] = density_at(pos, sample)
        del pos
    os.makedirs(OUT, exist_ok=True)
    for name, sl in (("p384a.bin", slice(0, a.na)), ("p384b.bin", slice(a.na, a.na + a.nb))):
        n = sl.stop - sl.start
        with open(os.path.join(OUT, name), "wb") as f:
            f.write(b"P384" + np.array([n], "<u4").tobytes() + np.array([BOX], "<f4").tobytes() + np.zeros(1, "<u4").tobytes())
            f.write(q["cdm"][sl].tobytes()); f.write(q["wdm3000"][sl].tobytes())
            f.write(dens["cdm"][sl].tobytes()); f.write(dens["wdm3000"][sl].tobytes())
        print(name, n, os.path.getsize(os.path.join(OUT, name)))
    for m in dens:
        print(m, "dens pctl", np.percentile(dens[m], [5, 50, 95, 99.9]))


if __name__ == "__main__":
    main()
