"""Render the 384^3 / L40 big box (a = 1) for the site: projected density maps and halo close-ups.

Visualisation only. Reads the kept a = 1 snapshots (COSMO3D1: 128-byte header, u32 ids, f32 pos,
f32 vel) and the matched-pair halo files of the 384 pipeline. Writes site/assets/bb/:

  slab_<model>.jpg   2048^2 projection of a 10 h^-1 Mpc slab through the whole 40 h^-1 Mpc box
  cut_<i>_<model>.jpg 640^2 projection of a 3 h^-1 Mpc cube around matched pair i (CDM and its warm twin)
  bigbox.json        slab geometry, halo markers for every matched pair (all three warm models),
                     cut-out metadata (masses, excl/FoF in both models, double ratio)

All models share one colour scale (same mean density, same log range), so brightness is comparable.

usage: python site/tools/render_bigbox.py
"""
import json, os
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "assets", "bb")
SNAP = r"D:\cosmo-runs-384\{}_n384_L40\snap_a1.0000.bin"
PAIRS = r"C:\cosmo-runs\analysis_v52\n384_L40\halos_{}_n384L40.npz"
MODELS = ["cdm", "wdm3000", "wdm1000", "wdm300"]
BOX, NS = 40.0, 384
N = NS ** 3
SLAB_W, SLAB_PX = 10.0, 2048  # base image; a 2x (4096) image is also written for deep zoom
CUT_W, CUT_PX = 3.0, 640


def load_pos(model):
    return np.memmap(SNAP.format(model), dtype="<f4", mode="r", offset=128 + 4 * N, shape=(N, 3))


def deposit(x, y, w, px):
    """2D cloud-in-cell deposit of points (x, y in [0, 1)) on a px^2 periodic grid."""
    fx, fy = x * px - 0.5, y * px - 0.5
    ix, iy = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
    dx, dy = fx - ix, fy - iy
    g = np.zeros(px * px)
    for ox, wx in ((0, 1 - dx), (1, dx)):
        for oy, wy in ((0, 1 - dy), (1, dy)):
            idx = ((iy + oy) % px) * px + (ix + ox) % px
            g += np.bincount(idx, weights=w * wx * wy, minlength=px * px)
    return g.reshape(px, px)


def gauss(img, s):
    """Periodic Gaussian blur via FFT (sigma in pixels)."""
    n = img.shape[0]
    k = np.fft.fftfreq(n)
    f = np.exp(-2 * (np.pi * s) ** 2 * (k[:, None] ** 2 + k[None, :] ** 2))
    return np.real(np.fft.ifft2(np.fft.fft2(img) * f))


def adaptive(g, k=1.0):
    """Sharp where dense, smooth where sparse (a cheap adaptive kernel); k scales the kernels in pixels."""
    m = g.mean()
    s1, s3, s8 = gauss(g, 0.7 * k), gauss(g, 2.5 * k), gauss(g, 7.0 * k)
    w1 = np.clip((np.log10(s3 / m + 1e-9) - 0.3) / 0.9, 0, 1)
    w3 = np.clip((np.log10(s8 / m + 1e-9) + 0.6) / 0.8, 0, 1)
    low = w3 * s3 + (1 - w3) * s8
    return w1 * s1 + (1 - w1) * low


# shared palette: deep space -> indigo -> violet -> magenta -> amber -> cream -> white
STOPS = [(0.00, (3, 4, 10)), (0.16, (14, 12, 42)), (0.32, (48, 22, 92)), (0.48, (122, 34, 120)),
         (0.62, (204, 70, 92)), (0.75, (246, 140, 64)), (0.87, (255, 214, 140)), (1.00, (255, 250, 238))]
LUT = np.zeros((1024, 3))
_t = np.linspace(0, 1, 1024)
for c in range(3):
    LUT[:, c] = np.interp(_t, [s[0] for s in STOPS], [s[1][c] for s in STOPS])


def colour(rho_over_mean, lo, hi, gamma=1.0):
    v = (np.log10(np.maximum(rho_over_mean, 1e-6)) - lo) / (hi - lo)
    v = np.clip(v, 0, 1) ** gamma
    return LUT[(v * 1023).astype(int)].astype(np.uint8)


def wrap(d):
    return (d + BOX / 2) % BOX - BOX / 2


def main():
    os.makedirs(OUT, exist_ok=True)
    halos = {m: np.load(PAIRS.format(m)) for m in MODELS[1:]}
    h3 = halos["wdm3000"]
    # slab through the most massive M3000 CDM halo
    z0 = float(h3["c_pos"][np.argmax(h3["c_fof"]), 2])
    # close-ups: two most massive, largest and smallest double ratio, two nearest the median
    lr = h3["lr_excl_over_fof"]
    order = np.argsort(lr)
    big = list(np.argsort(-h3["c_fof"])[:2])
    picks = []
    for i in big + [order[-1], order[0], order[len(order) // 2], order[len(order) // 2 + 3]]:
        if int(i) not in picks:
            picks.append(int(i))
    labels = {big[0]: "Most massive pair", big[1]: "Second most massive", int(order[-1]): "Largest double ratio",
              int(order[0]): "Smallest double ratio"}
    meta_cuts = []
    stats = {}
    for m in MODELS:
        print("model", m, flush=True)
        pos = np.asarray(load_pos(m))
        # --- slab
        dz = wrap(pos[:, 2] - z0)
        sel = np.abs(dz) < SLAB_W / 2
        p = pos[sel]
        px2 = 2 * SLAB_PX
        g = deposit(p[:, 0] / BOX % 1, p[:, 1] / BOX % 1, np.ones(len(p)), px2)
        mean = sel.sum() / px2 ** 2
        img = adaptive(g, 1.6) / mean
        stats[m] = dict(n_slab=int(sel.sum()), p999=float(np.percentile(img, 99.9)))
        big = Image.fromarray(colour(img, -0.9, 2.6, 0.8)[::-1])
        big.save(os.path.join(OUT, f"slab_{m}_4k.jpg"), quality=82, optimize=True, progressive=True)
        big.resize((SLAB_PX, SLAB_PX), Image.LANCZOS).save(os.path.join(OUT, f"slab_{m}.jpg"), quality=86, optimize=True, progressive=True)
        del p, g, img, sel, dz
        if m not in ("cdm", "wdm3000"):
            del pos
            continue
        # --- close-ups (centred on the CDM halo of each pair, same frame in both models)
        for k, i in enumerate(picks):
            c = h3["c_pos"][i]
            d = wrap(pos - c)
            s = np.all(np.abs(d) < CUT_W / 2, axis=1)
            # deposit on a 1.25x wider padded frame (same depth) so the periodic blur never wraps, then crop
            sp = (np.abs(d[:, 2]) < CUT_W / 2) & np.all(np.abs(d[:, :2]) < 1.25 * CUT_W / 2, axis=1)
            q = d[sp]
            pp = int(CUT_PX * 1.25)
            g = deposit(q[:, 0] / (1.25 * CUT_W) + 0.5, q[:, 1] / (1.25 * CUT_W) + 0.5, np.ones(len(q)), pp)
            mean_cut = N / BOX ** 3 * CUT_W ** 3 / CUT_PX ** 2
            o = (pp - CUT_PX) // 2
            img = adaptive(g)[o:o + CUT_PX, o:o + CUT_PX] / mean_cut
            Image.fromarray(colour(img, -0.3, 3.6, 0.9)[::-1]).save(os.path.join(OUT, f"cut_{k}_{m}.jpg"), quality=88, optimize=True, progressive=True)
            if m == "cdm":
                meta_cuts.append(dict(k=k, pair=i, label=labels.get(i, "Typical pair"), pos=[round(float(v), 3) for v in c],
                                      n_cube_cdm=int(s.sum())))
            else:
                meta_cuts[k]["n_cube_wdm"] = int(s.sum())
        del pos
    mp = float(h3["mp"])
    for mc in meta_cuts:
        i = mc["pair"]
        mc.update(fof_cdm=int(h3["c_fof"][i]), fof_wdm=int(h3["w_fof"][i]), excl_cdm=int(h3["c_excl"][i]), excl_wdm=int(h3["w_excl"][i]),
                  m200c_cdm=float(h3["c_m200c"][i]), r200c=round(float(h3["c_r200c"][i]), 4),
                  frac_cdm=round(float(h3["c_excl"][i] / h3["c_fof"][i]), 4), frac_wdm=round(float(h3["w_excl"][i] / h3["w_fof"][i]), 4),
                  ratio=round(float(np.exp(h3["lr_excl_over_fof"][i])), 4))
    markers = {}
    for m, h in halos.items():
        dz = wrap(h["c_pos"][:, 2] - z0)
        markers[m] = [[round(float(h["c_pos"][i, 0]), 3), round(float(h["c_pos"][i, 1]), 3), round(float(dz[i]), 3),
                       round(float(h["c_r200c"][i]), 4), int(h["c_fof"][i]), round(float(np.exp(h["lr_excl_over_fof"][i])), 4)]
                      for i in range(len(h["c_fof"]))]
    out = dict(source="384^3/L40 seed 42, a = 1 snapshots; halos_<model>_n384L40.npz (matched central pairs at n_min 20)",
               box=BOX, n_side=NS, mp_msun_h=mp, slab=dict(z0=round(z0, 3), width=SLAB_W, px=SLAB_PX), cut=dict(width=CUT_W, px=CUT_PX),
               colour=dict(slab_log_range=[-0.9, 2.6], cut_log_range=[-0.3, 3.6], note="log10(rho / mean), shared by all models"),
               marker_fields=["x", "y", "dz_from_slab_centre", "r200c_cdm", "fof_cdm_particles", "excl_over_fof_double_ratio"],
               markers=markers, cuts=meta_cuts, slab_stats=stats)
    with open(os.path.join(OUT, "bigbox.json"), "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(json.dumps(meta_cuts, indent=1))


if __name__ == "__main__":
    main()
