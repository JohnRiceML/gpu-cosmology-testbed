//! In-place 3D complex FFT on the CPU (rustfft + rayon). Layout idx = x + n (y + n z).
//! Forward uses e^{-i k x}; both directions are unnormalised. Deterministic: every line is
//! transformed independently with the same plan, so the thread schedule does not matter.

use rayon::prelude::*;
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftDirection, FftNum, FftPlanner};
use std::sync::Arc;

#[derive(Clone, Copy)]
struct SyncPtr<T>(*mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}

pub struct Fft3<T: FftNum> {
    n: usize,
    fwd: Arc<dyn Fft<T>>,
    inv: Arc<dyn Fft<T>>,
}

/// lines gathered per task in the strided (y, z) passes
const XB: usize = 8;

impl<T: FftNum> Fft3<T> {
    pub fn new(n: usize) -> Self {
        let mut p = FftPlanner::<T>::new();
        Self { n, fwd: p.plan_fft(n, FftDirection::Forward), inv: p.plan_fft(n, FftDirection::Inverse) }
    }

    pub fn forward(&self, g: &mut [Complex<T>]) {
        self.run(g, &self.fwd);
    }
    pub fn inverse(&self, g: &mut [Complex<T>]) {
        self.run(g, &self.inv);
    }

    fn run(&self, g: &mut [Complex<T>], plan: &Arc<dyn Fft<T>>) {
        let n = self.n;
        assert_eq!(g.len(), n * n * n);
        // x: contiguous rows
        g.par_chunks_mut(n * 64.min(n)).for_each(|rows| {
            let mut scratch = vec![Complex::new(T::zero(), T::zero()); plan.get_inplace_scratch_len()];
            plan.process_with_scratch(rows, &mut scratch);
        });
        let xb = XB.min(n);
        // y: per z-plane, blocks of xb columns
        g.par_chunks_mut(n * n).for_each(|plane| {
            let mut buf = vec![Complex::new(T::zero(), T::zero()); xb * n];
            let mut scratch = vec![Complex::new(T::zero(), T::zero()); plan.get_inplace_scratch_len()];
            for x0 in (0..n).step_by(xb) {
                for y in 0..n {
                    for l in 0..xb {
                        buf[l * n + y] = plane[x0 + l + n * y];
                    }
                }
                plan.process_with_scratch(&mut buf, &mut scratch);
                for y in 0..n {
                    for l in 0..xb {
                        plane[x0 + l + n * y] = buf[l * n + y];
                    }
                }
            }
        });
        // z: tasks (y, x-block); disjoint elements, so share the pointer
        let ptr = SyncPtr(g.as_mut_ptr());
        let nxb = n / xb;
        (0..n * nxb).into_par_iter().for_each_init(
            || (vec![Complex::new(T::zero(), T::zero()); xb * n], vec![Complex::new(T::zero(), T::zero()); plan.get_inplace_scratch_len()]),
            |(buf, scratch), task| {
                let p = ptr;
                let y = task / nxb;
                let x0 = (task % nxb) * xb;
                unsafe {
                    for z in 0..n {
                        let base = x0 + n * (y + n * z);
                        for l in 0..xb {
                            buf[l * n + z] = *p.0.add(base + l);
                        }
                    }
                    plan.process_with_scratch(buf, scratch);
                    for z in 0..n {
                        let base = x0 + n * (y + n * z);
                        for l in 0..xb {
                            *p.0.add(base + l) = buf[l * n + z];
                        }
                    }
                }
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_naive_dft() {
        let n = 8;
        let mut g: Vec<Complex<f64>> = (0..n * n * n).map(|i| Complex::new((i as f64 * 0.37).sin(), (i as f64 * 0.11).cos())).collect();
        let orig = g.clone();
        Fft3::<f64>::new(n).forward(&mut g);
        let tp = 2.0 * std::f64::consts::PI / n as f64;
        for &(kx, ky, kz) in &[(0, 0, 0), (1, 2, 3), (7, 0, 5), (4, 4, 4)] {
            let mut s = Complex::new(0.0, 0.0);
            for z in 0..n {
                for y in 0..n {
                    for x in 0..n {
                        let ph = -tp * ((kx * x + ky * y + kz * z) as f64);
                        s += orig[x + n * (y + n * z)] * Complex::new(ph.cos(), ph.sin());
                    }
                }
            }
            let v = g[kx + n * (ky + n * kz)];
            assert!((v - s).norm() < 1e-9, "{kx} {ky} {kz}: {v} vs {s}");
        }
        Fft3::<f64>::new(n).inverse(&mut g);
        for i in 0..g.len() {
            assert!((g[i] / (n * n * n) as f64 - orig[i]).norm() < 1e-12);
        }
    }
}
