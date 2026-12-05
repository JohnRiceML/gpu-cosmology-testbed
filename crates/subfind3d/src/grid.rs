//! Global periodic cell grid of all particles, for spherical-overdensity queries around
//! halo centres (all particles, not only FoF members, as in standard SO definitions).

use rayon::prelude::*;

pub struct Grid {
    pub ng: usize,
    pub cs: f64,
    pub l: f64,
    /// cell start offsets (ng^3 + 1)
    start: Vec<u32>,
    /// positions in cell order
    pts: Vec<[f32; 3]>,
}

impl Grid {
    pub fn build(pos: &[[f32; 3]], l: f64, ng: usize) -> Grid {
        let ng = ng.max(1);
        let cs = l / ng as f64;
        let cell = |p: [f32; 3]| -> usize {
            let c = |x: f32| ((x as f64 / cs) as usize).min(ng - 1);
            (c(p[2]) * ng + c(p[1])) * ng + c(p[0])
        };
        let mut keyed: Vec<(u32, u32)> = pos.par_iter().enumerate().map(|(i, &p)| (cell(p) as u32, i as u32)).collect();
        keyed.par_sort_unstable();
        let nc = ng * ng * ng;
        let mut start = vec![0u32; nc + 1];
        for &(k, _) in &keyed {
            start[k as usize + 1] += 1;
        }
        for c in 0..nc {
            start[c + 1] += start[c];
        }
        let pts = keyed.par_iter().map(|&(_, i)| pos[i as usize]).collect();
        Grid { ng, cs, l, start, pts }
    }

    /// Squared minimum-image distances of all particles within `r` of `c` (unsorted).
    pub fn dist2_within(&self, c: [f64; 3], r: f64, out: &mut Vec<f64>) {
        out.clear();
        let ng = self.ng as i64;
        let nr = (r / self.cs).ceil() as i64;
        let ci: Vec<i64> = (0..3).map(|k| ((c[k] / self.cs).floor() as i64).clamp(0, ng - 1)).collect();
        let range = |k: usize| -> Vec<i64> {
            if 2 * nr + 1 >= ng {
                (0..ng).collect()
            } else {
                (ci[k] - nr..=ci[k] + nr).map(|x| x.rem_euclid(ng)).collect()
            }
        };
        let (rx, ry, rz) = (range(0), range(1), range(2));
        let r2 = r * r;
        let half = 0.5 * self.l;
        let mi = |d: f64| {
            if d > half {
                d - self.l
            } else if d < -half {
                d + self.l
            } else {
                d
            }
        };
        for &z in &rz {
            for &y in &ry {
                for &x in &rx {
                    let k = ((z * ng + y) * ng + x) as usize;
                    for p in &self.pts[self.start[k] as usize..self.start[k + 1] as usize] {
                        let (dx, dy, dz) = (mi(p[0] as f64 - c[0]), mi(p[1] as f64 - c[1]), mi(p[2] as f64 - c[2]));
                        let d2 = dx * dx + dy * dy + dz * dz;
                        if d2 <= r2 {
                            out.push(d2);
                        }
                    }
                }
            }
        }
    }

    /// Spherical overdensity around `c`: the particle number `M` inside the first downward
    /// crossing of the enclosed mean number density through `n_thresh` (particles per comoving
    /// (Mpc/h)^3), scanning outward from the centre, and `R = (3 M / (4 pi n_thresh))^(1/3)`.
    /// `r_guess` is the initial search radius (enlarged until a crossing is found).
    pub fn so(&self, c: [f64; 3], n_thresh: f64, r_guess: f64) -> (u64, f64) {
        let mut r = r_guess.max(1e-6);
        let mut d2 = Vec::new();
        for _ in 0..12 {
            self.dist2_within(c, r, &mut d2);
            d2.sort_unstable_by(f64::total_cmp);
            let f = 4.0 / 3.0 * std::f64::consts::PI * n_thresh;
            for k in 1..d2.len() {
                // k + 1 particles within radius sqrt(d2[k])
                let dens_ok = (k + 1) as f64 >= f * d2[k] * d2[k].sqrt();
                if !dens_ok {
                    let m = k as u64;
                    return (m, (m as f64 / f).cbrt());
                }
            }
            if r >= 0.5 * self.l {
                break;
            }
            r = (r * 1.6).min(0.5 * self.l);
        }
        let m = d2.len() as u64;
        (m, (m as f64 / (4.0 / 3.0 * std::f64::consts::PI * n_thresh)).cbrt())
    }
}
