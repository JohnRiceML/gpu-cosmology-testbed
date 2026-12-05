//! Flat ΛCDM background, linear growth, Eisenstein & Hu (1998) no-wiggle transfer function,
//! Viel et al. (2005) WDM filter and σ8 normalisation.
//!
//! Code units: lengths in comoving Mpc/h, time in 1/H0 (H0 = 1), masses in M⊙/h.
//! Peculiar velocity v = a dx/dt in code units is (Mpc/h) H0 = 100 km/s.

use std::f64::consts::PI;

/// ρ_crit,0 in h² M⊙ / Mpc³ (= M⊙/h per (Mpc/h)³).
pub const RHO_CRIT: f64 = 2.775_366_27e11;
/// Code velocity unit (Mpc/h · H0) in km/s.
pub const VEL_UNIT_KMS: f64 = 100.0;
/// Viel et al. (2005) shape exponent.
pub const WDM_NU: f64 = 1.12;

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub omega_m: f64,
    pub omega_l: f64,
    pub omega_b: f64,
    pub h: f64,
    pub sigma8: f64,
    pub n_s: f64,
    pub t_cmb: f64,
}

impl Default for Params {
    fn default() -> Self {
        // spec defaults; Ω_b (only used by the EH no-wiggle shape) = 0.045, T_cmb = 2.7255 K
        Self { omega_m: 0.3, omega_l: 0.7, omega_b: 0.045, h: 0.7, sigma8: 0.8, n_s: 0.965, t_cmb: 2.7255 }
    }
}

impl Params {
    /// E(a) = H(a)/H0 (flat, matter + Λ).
    pub fn e(&self, a: f64) -> f64 {
        (self.omega_m / (a * a * a) + self.omega_l).sqrt()
    }
    pub fn omega_m_a(&self, a: f64) -> f64 {
        let e = self.e(a);
        self.omega_m / (a * a * a * e * e)
    }
    /// Mean comoving matter density, M⊙/h per (Mpc/h)³.
    pub fn rho_mean(&self) -> f64 {
        self.omega_m * RHO_CRIT
    }
    /// Particle mass for n³ particles in a box of side l (Mpc/h).
    pub fn particle_mass(&self, l: f64, n: u32) -> f64 {
        self.rho_mean() * l * l * l / (n as f64).powi(3)
    }

    /// Kick factor ∫ dt/a = ∫ da / (a² E) between a1 and a2 (H0 = 1).
    pub fn kick(&self, a1: f64, a2: f64) -> f64 {
        gauss_legendre(|l: f64| { let a = l.exp(); 1.0 / (a * self.e(a)) }, a1.ln(), a2.ln())
    }
    /// Drift factor ∫ dt/a² = ∫ da / (a³ E).
    pub fn drift(&self, a1: f64, a2: f64) -> f64 {
        gauss_legendre(|l: f64| { let a = l.exp(); 1.0 / (a * a * self.e(a)) }, a1.ln(), a2.ln())
    }

    /// EH98 no-wiggle transfer function, k in h/Mpc.
    pub fn t_eh_nw(&self, k: f64) -> f64 {
        let h = self.h;
        let omh2 = self.omega_m * h * h;
        let obh2 = self.omega_b * h * h;
        let fb = self.omega_b / self.omega_m;
        let theta = self.t_cmb / 2.7;
        let s = 44.5 * (9.83 / omh2).ln() / (1.0 + 10.0 * obh2.powf(0.75)).sqrt(); // Mpc
        let alpha_g = 1.0 - 0.328 * (431.0 * omh2).ln() * fb + 0.38 * (22.3 * omh2).ln() * fb * fb;
        let k_mpc = k * h;
        let ks = k_mpc * s;
        let gamma_eff = omh2 * (alpha_g + (1.0 - alpha_g) / (1.0 + (0.43 * ks).powi(4)));
        let q = k_mpc * theta * theta / gamma_eff;
        let l0 = (2.0 * std::f64::consts::E + 1.8 * q).ln();
        let c0 = 14.2 + 731.0 / (1.0 + 62.5 * q);
        l0 / (l0 + c0 * q * q)
    }
}

/// 16-point Gauss–Legendre on [a, b], applied on 8 equal sub-intervals (smooth integrands:
/// exact to ~1e-15 relative for the kick/drift integrands over any step).
pub fn gauss_legendre(f: impl Fn(f64) -> f64, a: f64, b: f64) -> f64 {
    const X: [f64; 8] = [
        0.0950125098376374, 0.2816035507792589, 0.4580167776572274, 0.6178762444026438,
        0.7554044083550030, 0.8656312023878318, 0.9445750230732326, 0.9894009349916499,
    ];
    const W: [f64; 8] = [
        0.1894506104550685, 0.1826034150449236, 0.1691565193950025, 0.1495959888165767,
        0.1246289712555339, 0.0951585116824928, 0.0622535239386479, 0.0271524594117541,
    ];
    if a == b {
        return 0.0;
    }
    let m = 8;
    let h = (b - a) / m as f64;
    let mut s = 0.0;
    for j in 0..m {
        let c = a + (j as f64 + 0.5) * h;
        let r = 0.5 * h;
        for i in 0..8 {
            s += W[i] * (f(c - r * X[i]) + f(c + r * X[i]));
        }
    }
    s * 0.5 * h
}

/// Linear growth D(a) (normalised to D(1) = 1) and f = dlnD/dlna, from RK4 integration of
///   D'' + (2 + dlnE/dlna) D' - (3/2) Ω_m(a) D = 0   (primes: d/dlna),
/// started in deep matter domination (a = 1e-5, D = a, D' = a).
#[derive(Clone, Debug)]
pub struct Growth {
    lna0: f64,
    dlna: f64,
    d: Vec<f64>,
    f: Vec<f64>,
}

impl Growth {
    pub fn new(p: &Params) -> Self {
        let lna0 = (1e-5f64).ln();
        let lna1 = (2.0f64).ln();
        let nstep = 40_000usize;
        let dlna = (lna1 - lna0) / nstep as f64;
        let rhs = |lna: f64, y: [f64; 2]| -> [f64; 2] {
            let a = lna.exp();
            let om = p.omega_m_a(a);
            let dlne = -1.5 * om; // flat matter + Λ
            [y[1], -(2.0 + dlne) * y[1] + 1.5 * om * y[0]]
        };
        let a0 = lna0.exp();
        let mut y = [a0, a0];
        let mut d = Vec::with_capacity(nstep + 1);
        let mut f = Vec::with_capacity(nstep + 1);
        d.push(y[0]);
        f.push(y[1] / y[0]);
        for i in 0..nstep {
            let x = lna0 + i as f64 * dlna;
            let k1 = rhs(x, y);
            let k2 = rhs(x + 0.5 * dlna, [y[0] + 0.5 * dlna * k1[0], y[1] + 0.5 * dlna * k1[1]]);
            let k3 = rhs(x + 0.5 * dlna, [y[0] + 0.5 * dlna * k2[0], y[1] + 0.5 * dlna * k2[1]]);
            let k4 = rhs(x + dlna, [y[0] + dlna * k3[0], y[1] + dlna * k3[1]]);
            for j in 0..2 {
                y[j] += dlna / 6.0 * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]);
            }
            d.push(y[0]);
            f.push(y[1] / y[0]);
        }
        let mut g = Self { lna0, dlna, d, f };
        let d1 = g.raw(0.0).0;
        for v in &mut g.d {
            *v /= d1;
        }
        g
    }
    fn raw(&self, lna: f64) -> (f64, f64) {
        let x = ((lna - self.lna0) / self.dlna).clamp(0.0, (self.d.len() - 2) as f64);
        let i = x.floor() as usize;
        let t = x - i as f64;
        // log-linear interpolation of D on the fine grid (error ~1e-9)
        let d = (self.d[i].ln() * (1.0 - t) + self.d[i + 1].ln() * t).exp();
        let f = self.f[i] * (1.0 - t) + self.f[i + 1] * t;
        (d, f)
    }
    pub fn d(&self, a: f64) -> f64 {
        self.raw(a.ln()).0
    }
    pub fn f(&self, a: f64) -> f64 {
        self.raw(a.ln()).1
    }
}

/// Heath (1977) integral solution D ∝ E(a) ∫_0^a da' / (a' E)³ (exact for flat ΛCDM), for tests.
pub fn growth_heath(p: &Params, a: f64) -> f64 {
    let g = |a: f64| {
        // substitute a = u² to remove the a^(3/2) behaviour at 0
        let i = gauss_legendre(
            |u: f64| {
                let x = u * u;
                if x == 0.0 { 0.0 } else { 2.0 * u / (x * p.e(x)).powi(3) }
            },
            0.0,
            a.sqrt(),
        );
        2.5 * p.omega_m * p.e(a) * i
    };
    g(a) / g(1.0)
}

/// WDM transfer function T(k) = [1 + (αk)^(2ν)]^(-5/ν).
pub fn wdm_transfer(alpha: f64, k: f64) -> f64 {
    if alpha <= 0.0 {
        return 1.0;
    }
    (1.0 + (alpha * k).powf(2.0 * WDM_NU)).powf(-5.0 / WDM_NU)
}

/// α such that T(k_hm) = 1/2 (T² = 1/4).
pub fn wdm_alpha_for_khm(k_hm: f64) -> f64 {
    (2f64.powf(WDM_NU / 5.0) - 1.0).powf(1.0 / (2.0 * WDM_NU)) / k_hm
}

/// Half-mode wavenumber for half-mode mass M_hm (M⊙/h): M_hm = (4π/3) ρ̄ (λ_hm/2)³, λ = 2π/k.
pub fn khm_for_mass(p: &Params, m_hm: f64) -> f64 {
    let lam = 2.0 * (3.0 * m_hm / (4.0 * PI * p.rho_mean())).cbrt();
    2.0 * PI / lam
}

pub fn half_mode_mass(p: &Params, k_hm: f64) -> f64 {
    let lam = 2.0 * PI / k_hm;
    4.0 / 3.0 * PI * p.rho_mean() * (lam / 2.0).powi(3)
}

fn tophat_w(x: f64) -> f64 {
    if x < 1e-3 {
        1.0 - x * x / 10.0
    } else {
        3.0 * (x.sin() - x * x.cos()) / (x * x * x)
    }
}

/// Linear z = 0 power spectrum P(k) = A k^n_s T_EH(k)² T_WDM(k)², A fixed by σ8 on the CDM spectrum.
#[derive(Clone, Debug)]
pub struct Linear {
    pub p: Params,
    pub amp: f64,
    pub wdm_alpha: f64,
}

impl Linear {
    pub fn new(p: Params, wdm_alpha: f64) -> Self {
        let mut l = Self { p, amp: 1.0, wdm_alpha: 0.0 };
        let s = l.sigma_r(8.0, 0.0);
        l.amp = (p.sigma8 / s).powi(2);
        l.wdm_alpha = wdm_alpha;
        l
    }
    pub fn p_cdm(&self, k: f64) -> f64 {
        if k <= 0.0 {
            return 0.0;
        }
        let t = self.p.t_eh_nw(k);
        self.amp * k.powf(self.p.n_s) * t * t
    }
    pub fn pk(&self, k: f64) -> f64 {
        let t = wdm_transfer(self.wdm_alpha, k);
        self.p_cdm(k) * t * t
    }
    /// σ(R) of the z = 0 linear field (top hat), optionally only modes with k > k_min.
    pub fn sigma_r(&self, r: f64, k_min: f64) -> f64 {
        let (l0, l1) = ((1e-5f64).max(k_min).ln(), (1e3f64).ln());
        let n = 6000;
        let h = (l1 - l0) / n as f64;
        let mut s = 0.0;
        for i in 0..=n {
            let k = (l0 + i as f64 * h).exp();
            let w = tophat_w(k * r);
            let v = k * k * k * self.pk(k) * w * w;
            let c = if i == 0 || i == n { 1.0 } else if i % 2 == 1 { 4.0 } else { 2.0 };
            s += c * v;
        }
        (s * h / 3.0 / (2.0 * PI * PI)).sqrt()
    }
    /// σ(M) at z = 0 for mass M (M⊙/h).
    pub fn sigma_m(&self, m: f64, k_min: f64) -> f64 {
        let r = (3.0 * m / (4.0 * PI * self.p.rho_mean())).cbrt();
        self.sigma_r(r, k_min)
    }
}

/// Sheth & Tormen (1999) multiplicity f(ν), ν = δc/σ.
pub fn f_sheth_tormen(sigma: f64) -> f64 {
    let (aa, a, p) = (0.3222, 0.707, 0.3);
    let nu = 1.686 / sigma;
    aa * (2.0 * a / PI).sqrt() * (1.0 + (a * nu * nu).powf(-p)) * nu * (-a * nu * nu / 2.0).exp()
}

/// Tinker et al. (2008) f(σ) for Δ = 200 (mean), z = 0.
pub fn f_tinker08(sigma: f64) -> f64 {
    let (aa, a, b, c) = (0.186, 1.47, 2.57, 1.19);
    aa * ((sigma / b).powf(-a) + 1.0) * (-c / (sigma * sigma)).exp()
}

/// dn/dlnM (h³/Mpc³) for a multiplicity function f(σ).
pub fn dndlnm(lin: &Linear, m: f64, k_min: f64, f: impl Fn(f64) -> f64) -> f64 {
    let dl = 0.02;
    let s0 = lin.sigma_m(m * (-dl as f64).exp(), k_min);
    let s1 = lin.sigma_m(m * (dl as f64).exp(), k_min);
    let s = lin.sigma_m(m, k_min);
    let dlns_inv_dlnm = -(s1.ln() - s0.ln()) / (2.0 * dl);
    lin.p.rho_mean() / m * f(s) * dlns_inv_dlnm
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn growth_matches_heath() {
        let p = Params::default();
        let g = Growth::new(&p);
        for &a in &[0.01, 1.0 / 64.0, 0.1, 0.3, 0.5, 0.8, 1.0] {
            let d1 = g.d(a);
            let d2 = growth_heath(&p, a);
            assert!((d1 / d2 - 1.0).abs() < 1e-6, "a={a} ode {d1} heath {d2}");
        }
        // f(a) ≈ Ω_m(a)^0.55 to < 1%
        for &a in &[0.1, 0.5, 1.0] {
            let f = g.f(a);
            let approx = p.omega_m_a(a).powf(0.55);
            assert!((f / approx - 1.0).abs() < 0.01, "a={a} f={f} approx={approx}");
        }
        // matter-dominated early: D ∝ a
        assert!((g.d(0.01) / g.d(0.005) - 2.0).abs() < 2e-3);
    }

    #[test]
    fn sigma8_normalised() {
        let lin = Linear::new(Params::default(), 0.0);
        assert!((lin.sigma_r(8.0, 0.0) - 0.8).abs() < 1e-6);
    }

    #[test]
    fn kick_drift_quadrature() {
        let p = Params { omega_m: 1.0, omega_l: 0.0, ..Params::default() };
        // EdS: ∫ da/(a² a^-1.5) = 2(√a2 - √a1); ∫ da/(a³ a^-1.5) = 2(1/√a1 - 1/√a2)
        let (a1, a2) = (0.02, 0.9);
        assert!((p.kick(a1, a2) - 2.0 * (a2.sqrt() - a1.sqrt())).abs() < 1e-12);
        assert!((p.drift(a1, a2) - 2.0 * (1.0 / a1.sqrt() - 1.0 / a2.sqrt())).abs() < 1e-10);
    }

    #[test]
    fn wdm_half_mode() {
        let p = Params::default();
        let k = khm_for_mass(&p, 1e10);
        let a = wdm_alpha_for_khm(k);
        assert!((wdm_transfer(a, k) - 0.5).abs() < 1e-12);
        assert!((half_mode_mass(&p, k) / 1e10 - 1.0).abs() < 1e-12);
    }
}
