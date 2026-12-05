//! Units and background cosmology.
//!
//! Positions: comoving Mpc/h. Velocities: peculiar, physical km/s. Masses: Msun/h.
//! With G = 4.30091e-9 Mpc (km/s)^2 / Msun the h factors cancel in G M / r if M is in Msun/h
//! and r in (physical) Mpc/h, so every energy is computed in those h-units:
//!
//! * physical separation  r = a * dx                                  [Mpc/h]
//! * Hubble rate          H(a) = 100 E(a)                              [km/s per Mpc/h]
//! * relative velocity    u = dv_pec + H(a) * a * dx                   [km/s]
//! * potential            Phi_i = -G m sum_j 1/sqrt(r_ij^2 + (a eps)^2) [(km/s)^2]
//! * rho_crit(a)          = 3 H(a)^2 / (8 pi G)                        [(Msun/h)/(Mpc/h)^3, physical]
//!
//! E(a) = sqrt(Om a^-3 + (1 - Om - OL) a^-2 + OL)  (flat LCDM: the curvature term is 0).

use crate::snapshot::Header;

pub const G: f64 = 4.30091e-9;

#[derive(Clone, Debug)]
pub struct Cosmo {
    pub a: f64,
    pub omega_m: f64,
    pub omega_l: f64,
    pub h: f64,
    pub box_size: f64,
    pub n_side: u32,
    pub n_total: u64,
    pub mp: f64,
    /// Plummer-equivalent softening, comoving Mpc/h.
    pub eps: f64,
}

impl Cosmo {
    pub fn from_header(h: &Header) -> Cosmo {
        Cosmo {
            a: h.a,
            omega_m: h.omega_m,
            omega_l: h.omega_l,
            h: h.h,
            box_size: h.box_size,
            n_side: h.n_side,
            n_total: h.n,
            mp: h.particle_mass,
            eps: h.softening,
        }
    }

    pub fn e_of_a(&self, a: f64) -> f64 {
        let ok = 1.0 - self.omega_m - self.omega_l;
        (self.omega_m / (a * a * a) + ok / (a * a) + self.omega_l).sqrt()
    }

    /// H(a) in km/s per (physical) Mpc/h.
    pub fn hubble(&self) -> f64 {
        100.0 * self.e_of_a(self.a)
    }

    /// Critical density at a, physical, (Msun/h)/(Mpc/h)^3.
    pub fn rho_crit(&self) -> f64 {
        let hh = self.hubble();
        3.0 * hh * hh / (8.0 * std::f64::consts::PI * G)
    }

    /// Mean matter density of the box from its particles, comoving (Msun/h)/(Mpc/h)^3.
    pub fn rho_mean_comoving(&self) -> f64 {
        self.n_total as f64 * self.mp / self.box_size.powi(3)
    }

    /// Mean interparticle spacing (comoving Mpc/h).
    pub fn spacing(&self) -> f64 {
        self.box_size / (self.n_total as f64).cbrt()
    }
}
