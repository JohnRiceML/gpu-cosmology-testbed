//! Matter power spectrum of a particle set (CPU): CIC on an m³ mesh, FFT, |δ_k|² / W_CIC²,
//! spherical bins (log-spaced). P(k) = V ⟨|δ_k|²⟩ with δ_k = FFT[δ] / m³.

use crate::fft3::Fft3;
use rayon::prelude::*;
use rustfft::num_complex::Complex32;

#[derive(Clone, Debug)]
pub struct PkBin {
    pub k: f64,
    pub p: f64,
    pub n_modes: u64,
    /// mean of the linear model over the bin's modes (filled by the caller's model)
    pub p_lin: f64,
}

pub fn cic_density(pos: &[[f32; 3]], m: usize, box_l: f64) -> Vec<f32> {
    // deterministic: each thread deposits a contiguous slab of particles into its own grid
    // (ordered fold), then the grids are summed in a fixed order.
    let inv = m as f64 / box_l;
    let nthreads = 8usize;
    let chunk = pos.len().div_ceil(nthreads).max(1);
    let grids: Vec<Vec<f32>> = pos
        .par_chunks(chunk)
        .map(|ps| {
            let mut g = vec![0f32; m * m * m];
            for x in ps {
                // v5: nodes at (j + 1/2) h. With nodes at j h the Lagrangian lattice (m = 2n)
                // sits on the CIC kernel kink, which adds an |s|-type, amplitude-independent
                // error to low-k modes; the half-cell shift only multiplies delta_k by a phase.
                let gx = [x[0] as f64 * inv - 0.5, x[1] as f64 * inv - 0.5, x[2] as f64 * inv - 0.5];
                let b = [gx[0].floor(), gx[1].floor(), gx[2].floor()];
                let f = [gx[0] - b[0], gx[1] - b[1], gx[2] - b[2]];
                let mi = m as i64;
                let i0 = [(b[0] as i64).rem_euclid(mi) as usize, (b[1] as i64).rem_euclid(mi) as usize, (b[2] as i64).rem_euclid(mi) as usize];
                for c in 0..8 {
                    let ix = (i0[0] + (c & 1)) % m;
                    let iy = (i0[1] + ((c >> 1) & 1)) % m;
                    let iz = (i0[2] + ((c >> 2) & 1)) % m;
                    let w = (if c & 1 != 0 { f[0] } else { 1.0 - f[0] }) * (if c & 2 != 0 { f[1] } else { 1.0 - f[1] }) * (if c & 4 != 0 { f[2] } else { 1.0 - f[2] });
                    g[ix + m * (iy + m * iz)] += w as f32;
                }
            }
            g
        })
        .collect();
    let mut out = vec![0f32; m * m * m];
    out.par_chunks_mut(m * m).enumerate().for_each(|(z, o)| {
        for g in &grids {
            for (a, b) in o.iter_mut().zip(&g[z * m * m..(z + 1) * m * m]) {
                *a += *b;
            }
        }
    });
    out
}

/// Measured P(k) in `nbins` log bins from the fundamental mode to the mesh Nyquist frequency.
pub fn power(pos: &[[f32; 3]], m: usize, box_l: f64, nbins: usize, fft: &Fft3<f32>) -> Vec<PkBin> {
    let rho = cic_density(pos, m, box_l);
    let norm = (m * m * m) as f64 / pos.len() as f64;
    let mut g: Vec<Complex32> = rho.par_iter().map(|&r| Complex32::new((r as f64 * norm - 1.0) as f32, 0.0)).collect();
    drop(rho);
    fft.forward(&mut g);
    bin_power(&g, m, box_l, nbins, true)
}

pub fn bin_power(g: &[Complex32], m: usize, box_l: f64, nbins: usize, deconvolve: bool) -> Vec<PkBin> {
    let kf = 2.0 * std::f64::consts::PI / box_l;
    let kny = kf * (m / 2) as f64;
    let (l0, l1) = (kf.ln(), kny.ln());
    let vol = box_l.powi(3);
    let inv_m3 = 1.0 / (m as f64).powi(3);
    let h = box_l / m as f64;
    let sinc = |x: f64| if x.abs() < 1e-6 { 1.0 } else { x.sin() / x };
    let sm = |i: usize| if i >= m / 2 { i as f64 - m as f64 } else { i as f64 };
    let parts: Vec<(Vec<f64>, Vec<f64>, Vec<u64>)> = (0..m)
        .into_par_iter()
        .map(|iz| {
            let mut sk = vec![0f64; nbins];
            let mut sp = vec![0f64; nbins];
            let mut sn = vec![0u64; nbins];
            for iy in 0..m {
                for ix in 0..m {
                    let k = [kf * sm(ix), kf * sm(iy), kf * sm(iz)];
                    let kk = (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]).sqrt();
                    if kk < kf * 0.999 || kk > kny {
                        continue;
                    }
                    let b = (((kk.ln() - l0) / (l1 - l0)) * nbins as f64).floor() as usize;
                    let b = b.min(nbins - 1);
                    let d = g[ix + m * (iy + m * iz)];
                    let mut p = ((d.re as f64).powi(2) + (d.im as f64).powi(2)) * inv_m3 * inv_m3 * vol;
                    if deconvolve {
                        let w = sinc(0.5 * k[0] * h) * sinc(0.5 * k[1] * h) * sinc(0.5 * k[2] * h);
                        p /= w.powi(4);
                    }
                    sk[b] += kk;
                    sp[b] += p;
                    sn[b] += 1;
                }
            }
            (sk, sp, sn)
        })
        .collect();
    let mut out = Vec::new();
    for b in 0..nbins {
        let (mut k, mut p, mut n) = (0.0, 0.0, 0u64);
        for (sk, sp, sn) in &parts {
            k += sk[b];
            p += sp[b];
            n += sn[b];
        }
        if n > 0 {
            out.push(PkBin { k: k / n as f64, p: p / n as f64, n_modes: n, p_lin: 0.0 });
        }
    }
    out
}

pub fn write_csv(path: &std::path::Path, bins: &[PkBin], shot: f64) -> std::io::Result<()> {
    let mut s = String::from("k_h_per_mpc,p_meas,p_shot,p_lin,n_modes\n");
    for b in bins {
        s += &format!("{:.6e},{:.6e},{:.6e},{:.6e},{}\n", b.k, b.p, shot, b.p_lin, b.n_modes);
    }
    std::fs::write(path, s)
}
