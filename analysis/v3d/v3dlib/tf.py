"""Linear-theory helpers for the spurious-halo limit (spec definitions).

k_hm: T_WDM(k_hm) = 1/2 with T = [1 + (alpha k)^(2 nu)]^(-5/nu), nu = 1.12, and
M_hm = (4 pi / 3) rho_bar (lambda_hm / 2)^3, lambda_hm = 2 pi / k_hm, so in particles
M_hm / m_p = (4 pi / 3) n_bar (pi / k_hm)^3.
k_peak: maximum of the dimensionless power Delta^2 ~ k^(3 + n_s) T_EH^2 T_WDM^2 (Eisenstein & Hu
1998 no-wiggle CDM transfer function; Omega_b is not in the snapshot header, default 0.045).
Wang & White (2007): M_lim = 10.1 rho_bar d k_peak^-2, i.e. 10.1 / (d k_peak)^2 particles.
"""
import math
import numpy as np

NU = 1.12


def k_hm(M):
    nbar = M.n_side ** 3 / M.box ** 3
    return math.pi * (4 * math.pi * nbar / (3 * M.mhm)) ** (1 / 3) if M.mhm else None


def alpha(M):
    k = k_hm(M)
    return (2 ** (NU / 5) - 1) ** (1 / (2 * NU)) / k if k else None


def t_eh_nowiggle(k, omega_m, h, omega_b=0.045, t_cmb=2.7255):
    """EH98 no-wiggle transfer function; k in h/Mpc."""
    om, ob = omega_m * h * h, omega_b * h * h
    fb = omega_b / omega_m
    th = t_cmb / 2.7
    s = 44.5 * math.log(9.83 / om) / math.sqrt(1 + 10 * ob ** 0.75)  # Mpc
    ag = 1 - 0.328 * math.log(431 * om) * fb + 0.38 * math.log(22.3 * om) * fb * fb
    kk = k * h  # 1/Mpc
    gam = omega_m * h * (ag + (1 - ag) / (1 + (0.43 * kk * s) ** 4))
    q = k * th * th / gam
    l0 = np.log(2 * math.e + 1.8 * q)
    c0 = 14.2 + 731 / (1 + 62.5 * q)
    return l0 / (l0 + c0 * q * q)


def k_peak(M, omega_b=0.045, n_s=0.965):
    if not M.mhm:
        return None
    kf, kny = 2 * math.pi / M.box, math.pi * M.n_side / M.box
    k = np.exp(np.linspace(math.log(kf), math.log(4 * kny), 4000))
    t = t_eh_nowiggle(k, M.omega_m, M.h, omega_b) * (1 + (alpha(M) * k) ** (2 * NU)) ** (-5 / NU)
    d2 = k ** (3 + n_s) * t * t
    return float(k[np.argmax(d2)])


def m_lim_particles(M, kp):
    return 10.1 / (M.spacing * kp) ** 2 if kp else None
