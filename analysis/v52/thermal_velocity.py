#!/usr/bin/env python
r"""Scale check for omitting WDM thermal velocities (paper v5.2, Limitations).

Bode, Ostriker & Turok (2001), appendix: scale velocity of the Fermi-Dirac relic distribution
  v_0(z) = 0.012 (1+z) (Omega_WDM/0.3)^(1/3) (h/0.65)^(2/3) (1 keV/m)^(4/3) km/s,
and the rms velocity v_rms = 3.571 v_0 (corrected 30 Nov: the first version reported v_0 as v_rms).
compared with the circular velocity V_200c of a halo of the half-mode mass,
  V_200c = (10 G H0 M_hm)^(1/3)   (M in M_sun/h, H0 = 100 h km/s/Mpc; the h factors cancel),
and with the starting redshift of the runs (a = 1/64, z = 63).
Writes thermal_velocity.json next to this script's --out (default C:\cosmo-runs\analysis_v52).
"""
import argparse, json, math, os

OM = 0.3
RHO_M = 2.775e11 * OM    # mean matter density, h^2 M_sun / Mpc^3


def free_stream_Mpch(vz0, a_i=1 / 64.0, n=20000):
    """int v(a)/(a^2 H) da, v(a) = vz0/a km/s, H = 100 E(a) km/s/(Mpc/h); midpoint rule in ln a."""
    tot, la0 = 0.0, math.log(a_i)
    dla = -la0 / n
    for i in range(n):
        a = math.exp(la0 + (i + 0.5) * dla)
        E = math.sqrt(OM / a ** 3 + 1 - OM)
        tot += vz0 / a / (a * a * 100 * E) * a * dla
    return tot

G = 4.30091e-9           # Mpc (km/s)^2 / M_sun
OMW, H = 0.255, 0.7


def v_rms(m_kev, z):
    return 3.571 * 0.012 * (1 + z) * (OMW / 0.3) ** (1 / 3) * (H / 0.65) ** (2 / 3) * (1.0 / m_kev) ** (4 / 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"C:\cosmo-runs\analysis_v52")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    models = {"300": (0.562, 9.528e10), "1000": (0.391, 3.176e11), "3000": (0.281, 9.528e11)}
    out = {"formula": "Bode, Ostriker & Turok 2001: v_rms = 3.571 v_0 (equation number to be confirmed by the author)", "z_init": 63.0,
           "free_streaming": "dx = int_{1/64}^{1} v_rms(a)/(a^2 H) da, v_rms(a) = v_rms(z=0)/a; R_hm = (3 M_hm / 4 pi rho_m)^(1/3); d = 20/128 Mpc/h",
           "models": {}}
    for k, (m, mhm) in models.items():
        v200 = (10 * G * 100 * mhm) ** (1 / 3)
        out["models"][k] = dict(m_kev=m, M_hm=mhm, v_rms_z63=v_rms(m, 63.0), v_rms_z0=v_rms(m, 0.0),
                                V200c_Mhm=v200, ratio_z63=v_rms(m, 63.0) / v200, ratio_z0=v_rms(m, 0.0) / v200)
        dx = free_stream_Mpch(v_rms(m, 0.0))
        rhm = (3 * mhm / (4 * math.pi * RHO_M)) ** (1 / 3)
        out["models"][k].update(dx_free_stream_Mpch=dx, R_hm_Mpch=rhm, dx_over_R_hm=dx / rhm, dx_over_d128=dx / (20 / 128))
        print(k, out["models"][k])
    json.dump(out, open(os.path.join(a.out, "thermal_velocity.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
