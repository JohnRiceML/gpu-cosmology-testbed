//! Initial conditions: Gaussian random field drawn directly in Fourier space, 2LPT (or
//! Zel'dovich) displacements and velocities on a regular n³ lattice.
//!
//! Fourier convention: δ(x) = Σ_k δ_k e^{ik·x}, ⟨|δ_k|²⟩ = P(k)/V. The complex unit-variance
//! white-noise amplitude of every mode is a hash of (seed, mode numbers (mx, my, mz)), so:
//! * every model (CDM, WDM ...) at one seed has identical phases and Rayleigh amplitudes;
//! * runs at different n share the same large-scale modes (|m| < n/2) at one seed.
//! Hermitian symmetry: the canonical half (mz > 0, or mz = 0 & my > 0, or mz = my = 0 & mx > 0)
//! is drawn, the other half is its conjugate; k = 0 and the Nyquist planes are zero.
//!
//! 2LPT (Scoccimarro 1998; Crocce, Pueblas & Scoccimarro 2006):
//!   x = q + Ψ1 + Ψ2,  Ψ1 = -∇φ1, ∇²φ1 = δ(q, a_init);
//!   Ψ2 = (D2/D1²) ∇φ2,  ∇²φ2 = Σ_{i<j} (φ1,ii φ1,jj - φ1,ij²),  D2/D1² = -3/7 Ω_m(a)^(-1/143);
//!   p = a² dx/dt = a² H(a) (f1 Ψ1 + f2 Ψ2),  f2 = 2 Ω_m(a)^(6/11).
//! Particles sit at grid nodes q = (i, j, k) L/n (no interpolation); ID = i + n (j + n k).

use crate::cosmology::{Growth, Linear};
use crate::fft3::Fft3;
use rayon::prelude::*;
use rustfft::num_complex::Complex64;

fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Complex Gaussian with ⟨|g|²⟩ = 1 for mode (mx, my, mz), from the seed alone.
pub fn mode_noise(seed: u64, mx: i64, my: i64, mz: i64) -> Complex64 {
    let off = 1i64 << 20;
    let key = ((mx + off) as u64) | (((my + off) as u64) << 21) | (((mz + off) as u64) << 42);
    let h1 = splitmix64(splitmix64(seed ^ 0x5EED_C05A_0000_0001) ^ key);
    let h2 = splitmix64(h1);
    let u1 = ((h1 >> 11) + 1) as f64 / (1u64 << 53) as f64; // (0, 1]
    let u2 = (h2 >> 11) as f64 / (1u64 << 53) as f64;
    let r = (-u1.ln()).sqrt();
    let t = 2.0 * std::f64::consts::PI * u2;
    Complex64::new(r * t.cos(), r * t.sin())
}

fn signed(i: usize, n: usize) -> i64 {
    if i < n / 2 { i as i64 } else { i as i64 - n as i64 }
}

/// δ_k at a_init on an n³ grid (index kx + n (ky + n kz)).
pub fn delta_k(n: usize, box_l: f64, seed: u64, lin: &Linear, growth_ratio: f64) -> Vec<Complex64> {
    let kf = 2.0 * std::f64::consts::PI / box_l;
    let vol = box_l.powi(3);
    let mut g = vec![Complex64::new(0.0, 0.0); n * n * n];
    // validation only: COSMO3D_MODES="mx,my,mz;..." keeps just these modes (and their conjugates)
    let only: Option<Vec<[i64; 3]>> = std::env::var("COSMO3D_MODES").ok().map(|s| {
        s.split(';').map(|t| {
            let v: Vec<i64> = t.split(',').map(|x| x.trim().parse().unwrap()).collect();
            [v[0], v[1], v[2]]
        }).collect()
    });
    let only = &only;
    g.par_chunks_mut(n * n).enumerate().for_each(|(iz, plane)| {
        let mz = signed(iz, n);
        for iy in 0..n {
            let my = signed(iy, n);
            for ix in 0..n {
                let mx = signed(ix, n);
                let nyq = -(n as i64) / 2;
                if mx == nyq || my == nyq || mz == nyq || (mx == 0 && my == 0 && mz == 0) {
                    continue;
                }
                if let Some(o) = only
                    && !o.iter().any(|m| (m[0] == mx && m[1] == my && m[2] == mz) || (m[0] == -mx && m[1] == -my && m[2] == -mz))
                {
                    continue;
                }
                let canon = mz > 0 || (mz == 0 && (my > 0 || (my == 0 && mx > 0)));
                let w = if canon { mode_noise(seed, mx, my, mz) } else { mode_noise(seed, -mx, -my, -mz).conj() };
                let k = kf * ((mx * mx + my * my + mz * mz) as f64).sqrt();
                let amp = (lin.pk(k) / vol).sqrt() * growth_ratio;
                plane[ix + n * iy] = w * amp;
            }
        }
    });
    g
}

pub struct IcOut {
    /// displacement s = x - q (comoving Mpc/h), per particle
    pub disp: Vec<[f32; 3]>,
    /// canonical momentum p = a² dx/dt (code units)
    pub mom: Vec<[f32; 3]>,
    pub rms_disp1: f64,
    pub rms_disp2: f64,
    pub max_disp: f64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IcOrder {
    Za,
    Lpt2,
}

/// Generate the particle ICs at a_init.
pub fn generate(n: usize, box_l: f64, seed: u64, lin: &Linear, growth: &Growth, a_init: f64, order: IcOrder) -> IcOut {
    let p = &lin.p;
    let fft = Fft3::<f64>::new(n);
    let dk_v = delta_k(n, box_l, seed, lin, growth.d(a_init));
    let dk = &dk_v;
    let kf = 2.0 * std::f64::consts::PI / box_l;
    let kvec = |idx: usize| -> [f64; 3] {
        let ix = idx % n;
        let iy = (idx / n) % n;
        let iz = idx / (n * n);
        [kf * signed(ix, n) as f64, kf * signed(iy, n) as f64, kf * signed(iz, n) as f64]
    };
    let i = Complex64::new(0.0, 1.0);
    // build a packed field c_a(k) + i c_b(k) from two real-field spectra and inverse-transform
    let pack = |fa: &(dyn Fn(usize, [f64; 3]) -> Complex64 + Sync), fb: &(dyn Fn(usize, [f64; 3]) -> Complex64 + Sync)| -> Vec<Complex64> {
        let mut g: Vec<Complex64> = (0..n * n * n).into_par_iter().map(|idx| {
            let k = kvec(idx);
            fa(idx, k) + i * fb(idx, k)
        }).collect();
        fft.inverse(&mut g);
        g
    };
    let k2 = |k: [f64; 3]| k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
    // Ψ1_k = i k δ_k / k²
    let psi1 = |c: usize| move |idx: usize, k: [f64; 3]| -> Complex64 {
        let kk = k2(k);
        if kk == 0.0 { Complex64::new(0.0, 0.0) } else { i * k[c] * dk[idx] / kk }
    };
    let zero = |_: usize, _: [f64; 3]| Complex64::new(0.0, 0.0);
    let g_xy = pack(&psi1(0), &psi1(1));

    let a = a_init;
    let mut s2: Vec<[f64; 3]> = Vec::new();
    let g_z;
    if order == IcOrder::Lpt2 {
        // φ1,ij = k_i k_j δ_k / k²
        let phi = |c1: usize, c2: usize| move |idx: usize, k: [f64; 3]| -> Complex64 {
            let kk = k2(k);
            if kk == 0.0 { Complex64::new(0.0, 0.0) } else { dk[idx] * (k[c1] * k[c2] / kk) }
        };
        let a1 = pack(&phi(0, 0), &phi(1, 1));
        let a2 = pack(&phi(2, 2), &phi(0, 1));
        let a3 = pack(&phi(0, 2), &phi(1, 2));
        let mut src: Vec<Complex64> = (0..n * n * n).into_par_iter().map(|j| {
            let (xx, yy) = (a1[j].re, a1[j].im);
            let (zz, xy) = (a2[j].re, a2[j].im);
            let (xz, yz) = (a3[j].re, a3[j].im);
            Complex64::new(xx * yy + xx * zz + yy * zz - xy * xy - xz * xz - yz * yz, 0.0)
        }).collect();
        drop((a1, a2, a3));
        fft.forward(&mut src);
        let norm = 1.0 / (n * n * n) as f64;
        let c2 = -3.0 / 7.0 * p.omega_m_a(a).powf(-1.0 / 143.0);
        // Ψ2_k = c2 i k φ2_k, φ2_k = -S_k / k²   (src holds S_k n³ after the forward FFT)
        let psi2 = |c: usize| {
            let src = &src;
            move |idx: usize, k: [f64; 3]| -> Complex64 {
                let kk = k2(k);
                let ix = idx % n;
                let iy = (idx / n) % n;
                let iz = idx / (n * n);
                if kk == 0.0 || ix == n / 2 || iy == n / 2 || iz == n / 2 {
                    Complex64::new(0.0, 0.0)
                } else {
                    -c2 * i * k[c] * src[idx] * norm / kk
                }
            }
        };
        let q_xy = pack(&psi2(0), &psi2(1));
        g_z = pack(&psi2(2), &psi1(2)); // re = Ψ2_z, im = Ψ1_z
        s2 = (0..n * n * n).into_par_iter().map(|j| [q_xy[j].re, q_xy[j].im, g_z[j].re]).collect();
    } else {
        g_z = pack(&zero, &psi1(2));
    }

    let f1 = growth.f(a);
    let f2 = 2.0 * p.omega_m_a(a).powf(6.0 / 11.0);
    let ah = a * a * p.e(a); // a² H with H0 = 1
    let npart = n * n * n;
    let mut disp = vec![[0f32; 3]; npart];
    let mut mom = vec![[0f32; 3]; npart];
    let (mut r1, mut r2, mut mx) = (0.0f64, 0.0f64, 0.0f64);
    for j in 0..npart {
        let d1 = [g_xy[j].re, g_xy[j].im, g_z[j].im];
        let d2 = if s2.is_empty() { [0.0; 3] } else { s2[j] };
        let mut dd = [0f32; 3];
        let mut pp = [0f32; 3];
        for c in 0..3 {
            dd[c] = (d1[c] + d2[c]) as f32;
            pp[c] = (ah * (f1 * d1[c] + f2 * d2[c])) as f32;
        }
        r1 += d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2];
        r2 += d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2];
        mx = mx.max(((d1[0] + d2[0]).powi(2) + (d1[1] + d2[1]).powi(2) + (d1[2] + d2[2]).powi(2)).sqrt());
        disp[j] = dd;
        mom[j] = pp;
    }
    IcOut { disp, mom, rms_disp1: (r1 / npart as f64).sqrt(), rms_disp2: (r2 / npart as f64).sqrt(), max_disp: mx }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cosmology::Params;

    #[test]
    fn hermitian_and_variance() {
        let lin = Linear::new(Params::default(), 0.0);
        let n = 16;
        let dk = delta_k(n, 100.0, 7, &lin, 1.0);
        let mut g = dk.clone();
        Fft3::<f64>::new(n).inverse(&mut g);
        let maxim = g.iter().map(|c| c.im.abs()).fold(0.0, f64::max);
        let maxre = g.iter().map(|c| c.re.abs()).fold(0.0, f64::max);
        assert!(maxim < 1e-12 * maxre.max(1.0), "imag {maxim} vs re {maxre}");
        // mode noise has unit mean power
        let mut s = 0.0;
        let m = 20000;
        for j in 0..m {
            s += mode_noise(3, j, 1, 2).norm_sqr();
        }
        assert!((s / m as f64 - 1.0).abs() < 0.03);
    }

    #[test]
    fn same_phases_across_resolution() {
        let lin = Linear::new(Params::default(), 0.0);
        let a = delta_k(16, 50.0, 11, &lin, 1.0);
        let b = delta_k(32, 50.0, 11, &lin, 1.0);
        // mode (1, 2, -3)
        let ia = 1 + 16 * (2 + 16 * (16 - 3));
        let ib = 1 + 32 * (2 + 32 * (32 - 3));
        assert!((a[ia] - b[ib]).norm() < 1e-14 * a[ia].norm().max(1e-30));
    }
}
