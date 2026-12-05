#!/usr/bin/env python
r"""Two-point clustering validation of the 3D runs (a = 1): measured P(k) and xi(r) against
linear theory, Halofit (Takahashi et al. 2012) and, for WDM/CDM ratios, the nonlinear WDM fit of
Viel et al. (2012). numpy only.

Measurement (independent of the code's own pk_*.csv):
  P(k)  CIC on a 256^3 grid, CIC window deconvolved, Poisson shot noise V/N subtracted; the
        folding method (positions mod L/f) extends k: fold 1 for k < 0.5 k_Ny, fold 4 up to
        0.5*4 k_Ny, fold 16 beyond (to 0.5*16 k_Ny ~ 320 h/Mpc at L = 20).
  xi(r) (a) direct: inverse FFT of |delta_k|^2 on the fold-1 grid, spherically averaged
        (valid for r >= 3 cells); (b) Hankel transform of the stitched P(k):
        xi(r) = int dk k^2 P(k) sin(kr)/(kr) / (2 pi^2) on k_f <= k <= k_max with a Gaussian damping
        exp(-(k/k_d)^2), k_d = 100 h/Mpc. Predictions are transformed with the SAME k range and
        damping, so measured and predicted xi are compared like for like (the box's missing
        k < k_f modes are missing from both).

Predictions (same cosmology as the code: EH98 no-wiggle, Om 0.3, Ob 0.045, h 0.7, s8 0.8, ns 0.965):
  linear       A k^ns T_EH^2 T_WDM^2 (identical to crates/cosmo3d/src/cosmology.rs)
  halofit      Takahashi et al. 2012 on the full linear spectrum. (A 'box-truncated' variant, k < k_f
               removed from the spectral parameters, was tried and dropped: Halofit's fitted
               parameters assume the full spectrum, so it is not a valid finite-box correction; the
               box effect is measured directly with larger boxes in bigbox.py.)
  viel12       WDM/CDM nonlinear ratio (1 + (a k)^(nu l))^(-s/nu), nu 3, l 0.6, s 0.4,
               a = 0.0476 (1 keV/m)^1.85 ((1+z)/2)^1.3; calibrated for m >= 0.5 keV, k <= 10 h/Mpc.

    python clustering_check.py [--root C:\cosmo-runs\exp-3d] [--out C:\cosmo-runs\analysis_clustering]
"""
import argparse, glob, json, math, os, re, time
import numpy as np

RHO_CRIT = 2.77536627e11
P = dict(om=0.3, ol=0.7, ob=0.045, h=0.7, s8=0.8, ns=0.965, tcmb=2.7255)
WDM_NU = 1.12


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- linear theory
def t_eh_nw(k):
    h, om, ob = P["h"], P["om"], P["ob"]
    omh2, obh2, fb = om * h * h, ob * h * h, ob / om
    theta = P["tcmb"] / 2.7
    s = 44.5 * math.log(9.83 / omh2) / math.sqrt(1 + 10 * obh2 ** 0.75)
    ag = 1 - 0.328 * math.log(431 * omh2) * fb + 0.38 * math.log(22.3 * omh2) * fb * fb
    kmpc = k * h
    geff = omh2 * (ag + (1 - ag) / (1 + (0.43 * kmpc * s) ** 4))
    q = kmpc * theta * theta / geff
    l0 = np.log(2 * math.e + 1.8 * q)
    c0 = 14.2 + 731 / (1 + 62.5 * q)
    return l0 / (l0 + c0 * q * q)


def t_wdm(alpha, k):
    return np.ones_like(k) if alpha <= 0 else (1 + (alpha * k) ** (2 * WDM_NU)) ** (-5 / WDM_NU)


def tophat(x):
    x = np.asarray(x, float)
    out = np.empty_like(x)
    s = x < 1e-3
    out[s] = 1 - x[s] ** 2 / 10
    xs = x[~s]
    out[~s] = 3 * (np.sin(xs) - xs * np.cos(xs)) / xs ** 3
    return out


LNK = np.linspace(math.log(1e-5), math.log(1e3), 6001)
KG = np.exp(LNK)


def simpson_lnk(v):
    w = np.ones_like(v); w[1:-1:2] = 4; w[2:-1:2] = 2
    return (w * v).sum() * (LNK[1] - LNK[0]) / 3


AMP = 1.0
AMP = (P["s8"] / math.sqrt(simpson_lnk(KG ** 3 * KG ** P["ns"] * t_eh_nw(KG) ** 2 * tophat(8 * KG) ** 2) / (2 * math.pi ** 2))) ** 2


def p_lin(k, alpha=0.0):
    k = np.asarray(k, float)
    return AMP * k ** P["ns"] * t_eh_nw(k) ** 2 * t_wdm(alpha, k) ** 2


# ----------------------------------------------------------------------------- halofit (Takahashi 2012)
def halofit(k, plin_fn, kmin=0.0):
    """Nonlinear P(k) at z = 0 from a linear spectrum function. kmin > 0 is a diagnostic only (not a
    valid finite-box correction, see the module docstring) and is not used in any result."""
    D2 = lambda kk: kk ** 3 * plin_fn(kk) / (2 * math.pi ** 2)
    mask = KG >= kmin
    d2g = D2(KG) * mask

    def lns2(lnR):
        R = math.exp(lnR)
        return math.log(simpson_lnk(d2g * np.exp(-(KG * R) ** 2)))
    lo, hi = math.log(1e-3), math.log(1e2)          # sigma decreases with R
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if lns2(mid) > 0:
            lo = mid
        else:
            hi = mid
    lnR = 0.5 * (lo + hi)
    e = 1e-3
    d1 = (lns2(lnR + e) - lns2(lnR - e)) / (2 * e)
    dd = (lns2(lnR + e) - 2 * lns2(lnR) + lns2(lnR - e)) / e ** 2
    ksig, n, C = math.exp(-lnR), -3 - d1, -dd
    om, ode, w = P["om"], P["ol"], -1.0
    an = 10 ** (1.5222 + 2.8553 * n + 2.3706 * n * n + 0.9903 * n ** 3 + 0.2250 * n ** 4 - 0.6038 * C + 0.1749 * ode * (1 + w))
    bn = 10 ** (-0.5642 + 0.5864 * n + 0.5716 * n * n - 1.5474 * C + 0.2279 * ode * (1 + w))
    cn = 10 ** (0.3698 + 2.0404 * n + 0.8161 * n * n + 0.5869 * C)
    gn = 0.1971 - 0.0843 * n + 0.8460 * C
    alpha = abs(6.0835 + 1.3373 * n - 0.1959 * n * n - 5.5274 * C)
    beta = 2.0379 - 0.7354 * n + 0.3157 * n * n + 1.2490 * n ** 3 + 0.3980 * n ** 4 - 0.1682 * C
    nu = 10 ** (5.2105 + 3.6902 * n)
    f1, f2, f3 = om ** -0.0307, om ** -0.0585, om ** 0.0743
    k = np.asarray(k, float)
    d2l = D2(k)
    y = k / ksig
    d2q = d2l * ((1 + d2l) ** beta / (1 + alpha * d2l)) * np.exp(-(y / 4 + y * y / 8))
    d2h = an * y ** (3 * f1) / (1 + bn * y ** f2 + (cn * f3 * y) ** (3 - gn)) / (1 + nu / y ** 2)
    return (d2q + d2h) * 2 * math.pi ** 2 / k ** 3, dict(ksigma=ksig, neff=n, C=C)


def m_wdm_kev(alpha_lin):
    """Viel et al. (2005) relation inverted (Omega_WDM = Om - Ob, h = 0.7)."""
    ow = P["om"] - P["ob"]
    return (alpha_lin / (0.049 * (ow / 0.25) ** 0.11 * (P["h"] / 0.7) ** 1.22)) ** (-1 / 1.11)


def viel12_ratio(k, m_kev, z=0.0):
    a = 0.0476 * (1.0 / m_kev) ** 1.85 * ((1 + z) / 2) ** 1.3
    nu, l, s = 3.0, 0.6, 0.4
    return (1 + (a * k) ** (nu * l)) ** (-s / nu)


# ----------------------------------------------------------------------------- measurement
def read_pos(path):
    raw = np.fromfile(path, dtype=np.uint8)
    assert bytes(raw[:8]) == b"COSMO3D1"
    n = (raw.size - 128) // 28
    return np.frombuffer(raw[128 + 4 * n:128 + 16 * n].tobytes(), "<f4").reshape(n, 3).astype(np.float64)


def cic(pos, L, ng):
    g = pos / L * ng
    i0 = np.floor(g).astype(np.int64)
    d = g - i0
    i0 %= ng
    i1 = (i0 + 1) % ng
    rho = np.zeros(ng ** 3)
    for ax, wx in ((i0[:, 0], 1 - d[:, 0]), (i1[:, 0], d[:, 0])):
        for ay, wy in ((i0[:, 1], 1 - d[:, 1]), (i1[:, 1], d[:, 1])):
            for az, wz in ((i0[:, 2], 1 - d[:, 2]), (i1[:, 2], d[:, 2])):
                rho += np.bincount((ax * ng + ay) * ng + az, weights=wx * wy * wz, minlength=ng ** 3)
    return rho.reshape(ng, ng, ng)


def kgrid(L, ng):
    kf = 2 * math.pi / L
    k1 = np.fft.fftfreq(ng, 1.0 / ng) * kf
    kz = np.fft.rfftfreq(ng, 1.0 / ng) * kf
    return k1[:, None, None], k1[None, :, None], kz[None, None, :]


def pk_fold(pos, L, ng, fold, edges):
    Lf = L / fold
    rho = cic(np.mod(pos, Lf), Lf, ng)
    delta = rho / rho.mean() - 1
    dk = np.fft.rfftn(delta)
    kx, ky, kz = kgrid(Lf, ng)
    kny = math.pi * ng / Lf
    w = (np.sinc(kx / (2 * kny)) * np.sinc(ky / (2 * kny)) * np.sinc(kz / (2 * kny))) ** 2
    # folded coefficients equal the full-box ones at k = multiples of fold*k_f, so normalise by the
    # FULL volume L^3 (= fold^3 Lf^3); shot noise is then L^3/N
    pk3 = (np.abs(dk) ** 2) * L ** 3 / ng ** 6 / w ** 2 - L ** 3 / len(pos)
    kk = np.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    # rfft half-plane: double-count interior kz planes
    mult = np.full(kz.shape, 2.0); mult[..., 0] = 1.0
    if ng % 2 == 0:
        mult[..., -1] = 1.0
    mult = np.broadcast_to(mult, kk.shape)
    idx = np.digitize(kk.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1) & (kk.ravel() > 0)
    nb = len(edges) - 1
    cnt = np.bincount(idx[ok], weights=mult.ravel()[ok], minlength=nb)
    psum = np.bincount(idx[ok], weights=(pk3.ravel() * mult.ravel())[ok], minlength=nb)
    ksum = np.bincount(idx[ok], weights=(kk.ravel() * mult.ravel())[ok], minlength=nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        return ksum / cnt, psum / cnt, cnt, kny, delta, dk


def xi_direct(dk, L, ng, redges):
    xi3 = np.fft.irfftn(np.abs(dk) ** 2, s=(ng, ng, ng)) / ng ** 3
    x = np.fft.fftfreq(ng, 1.0 / ng) * (L / ng)
    r = np.sqrt(x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2)
    idx = np.digitize(r.ravel(), redges) - 1
    ok = (idx >= 0) & (idx < len(redges) - 1)
    nb = len(redges) - 1
    cnt = np.bincount(idx[ok], minlength=nb)
    s = np.bincount(idx[ok], weights=xi3.ravel()[ok], minlength=nb)
    rs = np.bincount(idx[ok], weights=r.ravel()[ok], minlength=nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        return rs / cnt, s / cnt


def measure(snap, L, ng=256):
    pos = read_pos(snap)
    kf = 2 * math.pi / L
    out_k, out_p = [], []
    kny1 = math.pi * ng / L
    folds = ((1, kf * 0.999, 0.5 * kny1), (4, 0.5 * kny1, 0.5 * 4 * kny1), (16, 0.5 * 4 * kny1, 0.5 * 16 * kny1))
    xi_d = None
    for fold, klo, khi in folds:
        edges = np.exp(np.linspace(math.log(klo), math.log(khi), 1 + (16 if fold == 1 else 10)))
        if fold == 1:   # fine linear bins at the lowest k (few modes)
            edges = np.unique(np.concatenate([kf * (np.arange(1, 8) - 0.5), edges[edges > 7.5 * kf]]))
        k, p, c, _, _, dk = pk_fold(pos, L, ng, fold, edges)
        good = c > 0
        out_k.append(k[good]); out_p.append(p[good])
        if fold == 1:
            redges = np.exp(np.linspace(math.log(3 * L / ng), math.log(L / 4), 25))
            xi_d = xi_direct(dk, L, ng, redges)
        del dk
    return np.concatenate(out_k), np.concatenate(out_p), xi_d, len(pos)


# ----------------------------------------------------------------------------- Hankel transform
RG = np.exp(np.linspace(math.log(0.02), math.log(5.0), 60))
KD = 100.0


def xi_hankel(kgrid_, pk_, kmin, kmax, rr=RG):
    """xi(r) from P(k) tabulated on kgrid_ (log-interpolated), k in [kmin, kmax], damped."""
    lk = np.linspace(math.log(kmin), math.log(kmax), 20000)
    k = np.exp(lk)
    lp = np.interp(lk, np.log(kgrid_), np.log(np.maximum(pk_, 1e-30)))
    pk = np.exp(lp) * np.exp(-(k / KD) ** 2)
    out = []
    for r in rr:
        kr = k * r
        out.append(np.trapezoid(k ** 3 * pk * np.sin(kr) / kr, lk) / (2 * math.pi ** 2))
    return np.array(out)


# ----------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"C:\cosmo-runs\exp-3d")
    ap.add_argument("--out", default=r"C:\cosmo-runs\analysis_clustering")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = sorted(d for d in os.listdir(a.root) if re.fullmatch(r"(cdm|wdm\d+)_(s4[2-6]|L40)", d))
    if a.only:
        runs = [r for r in runs if re.search(a.only, r)]
    meas = {}
    for r in runs:
        snap = os.path.join(a.root, r, "snap_a1.0000.bin")
        meta = json.load(open(os.path.join(a.root, r, "snap_a1.0000.json")))
        cache = os.path.join(a.out, f"meas_{r}.npz")
        if os.path.isfile(cache):
            z = np.load(cache)
            meas[r] = dict(k=z["k"], p=z["p"], xr=z["xr"], xd=z["xd"], L=float(z["L"]), alpha=float(z["alpha"]), n=int(z["n"]))
            continue
        t0 = time.time()
        k, p, (xr, xd), n = measure(snap, meta["box"])
        np.savez(cache, k=k, p=p, xr=xr, xd=xd, L=meta["box"], alpha=meta["wdm_alpha"], n=n)
        meas[r] = dict(k=k, p=p, xr=xr, xd=xd, L=meta["box"], alpha=meta["wdm_alpha"], n=n)
        log(f"{r}: {len(k)} k-bins, {time.time() - t0:.1f}s")
    json.dump({"runs": list(meas)}, open(os.path.join(a.out, "runs.json"), "w"))
    log("measurement done")


if __name__ == "__main__":
    main()
