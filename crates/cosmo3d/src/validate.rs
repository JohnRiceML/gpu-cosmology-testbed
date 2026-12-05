//! Validation tools: force accuracy against Ewald, FoF mass function against Sheth–Tormen /
//! Tinker, linear growth of the measured P(k), GPU-vs-CPU PM benchmark.

use std::f64::consts::PI;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use crate::cosmology::{self, Growth, Linear, Params};
use crate::gpu::{self, Particle, PmMode, Setup, Sim};
use crate::snapshot;

/// Ewald-summed periodic Newtonian acceleration at displacement d from a unit-G·m point mass
/// (uniform neutralising background), box l.
pub fn ewald(d: [f64; 3], l: f64) -> [f64; 3] {
    let alpha = 2.0 / l;
    let mut g = [0.0; 3];
    for nx in -3i32..=3 {
        for ny in -3i32..=3 {
            for nz in -3i32..=3 {
                let r = [d[0] + nx as f64 * l, d[1] + ny as f64 * l, d[2] + nz as f64 * l];
                let rr = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
                if rr == 0.0 {
                    continue;
                }
                let f = (erfc(alpha * rr) + 2.0 * alpha * rr / PI.sqrt() * (-alpha * alpha * rr * rr).exp()) / (rr * rr * rr);
                for c in 0..3 {
                    g[c] -= r[c] * f;
                }
            }
        }
    }
    let kf = 2.0 * PI / l;
    for mx in -6i32..=6 {
        for my in -6i32..=6 {
            for mz in -6i32..=6 {
                if mx == 0 && my == 0 && mz == 0 {
                    continue;
                }
                let k = [kf * mx as f64, kf * my as f64, kf * mz as f64];
                let k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
                let f = 4.0 * PI / (l * l * l) / k2 * (-k2 / (4.0 * alpha * alpha)).exp() * (k[0] * d[0] + k[1] * d[1] + k[2] * d[2]).sin();
                for c in 0..3 {
                    g[c] -= k[c] * f;
                }
            }
        }
    }
    g
}

/// erfc (double precision, Numerical Recipes erfcc, |rel err| < 1.2e-7) -- adequate for Ewald.
pub fn erfc(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let ans = t * (-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))).exp();
    if x >= 0.0 { ans } else { 2.0 - ans }
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / (1u64 << 53) as f64
    }
    fn dir(&mut self) -> [f64; 3] {
        let z = 2.0 * self.next() - 1.0;
        let t = 2.0 * PI * self.next();
        let s = (1.0 - z * z).sqrt();
        [s * t.cos(), s * t.sin(), z]
    }
}

/// Two-particle force test: source + test particle at separation r (random position and
/// direction), GPU P³M acceleration of the test particle vs Ewald with Plummer softening on the
/// nearest image. Writes per-pair rows and per-bin rms/max relative errors.
pub fn force_test(n: u32, box_l: f64, pairs: usize, out: &Path, pm_mode: PmMode, subtract_self: bool) -> String {
    let (mut self_max, mut self_sum, mut self_n) = (0.0f64, 0.0f64, 0usize);
    let p = Params::default();
    let mut setup = Setup::new(n, box_l, p.omega_m);
    setup.pm_mode = pm_mode;
    let gm = 1.5 * p.omega_m * box_l.powi(3) / (4.0 * PI * (n as f64).powi(3));
    let eps = setup.eps;
    let cell = box_l / setup.mesh as f64;
    let mut sim = Sim::new(gpu::init_gpu(), setup.clone(), 2);
    let mut rng = Lcg(12345);
    let lat = box_l / n as f64;
    let r_min = 0.02 * cell;
    let r_max = 0.45 * box_l;
    let mut rows = Vec::new();
    for k in 0..pairs {
        let r = r_min * (r_max / r_min).powf((k as f64 + 0.5) / pairs as f64);
        let x0 = [rng.next() * box_l, rng.next() * box_l, rng.next() * box_l];
        let u = rng.dir();
        let x1 = [x0[0] + r * u[0], x0[1] + r * u[1], x0[2] + r * u[2]];
        // particle i sits at lattice q(i) + s: q(0) = 0, q(1) = (lat, 0, 0)
        let q = [[0.0, 0.0, 0.0], [lat, 0.0, 0.0]];
        let mut parts = [Particle::default(); 2];
        for (i, x) in [x0, x1].iter().enumerate() {
            for c in 0..3 {
                let mut s = x[c] - q[i][c];
                s -= box_l * (s / box_l + 0.5).floor();
                parts[i].pos[c] = s as f32;
            }
        }
        let g = sim.accelerations(&parts);
        // self-force of each particle alone (same position): subtracted to isolate the pair force
        let mut alone = [[0f64; 3]; 2];
        for i in 0..2 {
            let mut one = [Particle::default(); 1];
            for c in 0..3 {
                let mut s = [x0, x1][i][c];
                s -= box_l * (s / box_l + 0.5).floor();
                one[0].pos[c] = s as f32;
            }
            alone[i] = sim.accelerations(&one)[0];
        }
        // reference on particle 1 (d = x1 - x0) and on particle 0 (d = -d)
        let d = [r * u[0], r * u[1], r * u[2]];
        for (i, sign) in [(1usize, 1.0), (0usize, -1.0)] {
            let gi = if subtract_self { [g[i][0] - alone[i][0], g[i][1] - alone[i][1], g[i][2] - alone[i][2]] } else { g[i] };
            let sf = (alone[i][0].powi(2) + alone[i][1].powi(2) + alone[i][2].powi(2)).sqrt();
            self_max = self_max.max(sf);
            self_sum += sf * sf;
            self_n += 1;
            let dd = [sign * d[0], sign * d[1], sign * d[2]];
            let e = ewald(dd, box_l);
            let soft = 1.0 / (r * r * r) - 1.0 / (r * r + eps * eps).powf(1.5);
            let gref = [gm * (e[0] + dd[0] * soft), gm * (e[1] + dd[1] * soft), gm * (e[2] + dd[2] * soft)];
            let nref = (gref[0] * gref[0] + gref[1] * gref[1] + gref[2] * gref[2]).sqrt();
            let err = ((gi[0] - gref[0]).powi(2) + (gi[1] - gref[1]).powi(2) + (gi[2] - gref[2]).powi(2)).sqrt() / nref;
            let rad = -(gi[0] * dd[0] + gi[1] * dd[1] + gi[2] * dd[2]) / r;
            let rad_ref = -(gref[0] * dd[0] + gref[1] * dd[1] + gref[2] * dd[2]) / r;
            rows.push((r, err, rad / rad_ref - 1.0));
        }
    }
    let mut f = std::fs::File::create(out).unwrap();
    let _ = writeln!(f, "r_mpc_h,r_over_cell,rel_err_vec,rel_err_radial");
    for (r, e, er) in &rows {
        let _ = writeln!(f, "{r:.6e},{:.5},{e:.5e},{er:.5e}", r / cell);
    }
    // bins in r / cell
    let edges = [0.0, 0.1, 0.3, 1.0, 2.0, 4.0, 6.25, 10.0, 30.0, 100.0, 1e9];
    let mut s = format!(
        "force test ({:?} PM): mesh {}^3, cell {:.5} Mpc/h, r_s {:.3} cells, r_cut {:.2} cells, eps {:.4} cells; {} pairs x 2\n  r/cell range        n   rms|dg|/g   max|dg|/g   mean radial err\n",
        pm_mode, setup.mesh, cell, setup.rs_cells, setup.r_cut() / cell, eps / cell, pairs
    );
    for w in edges.windows(2) {
        let sel: Vec<_> = rows.iter().filter(|(r, _, _)| r / cell >= w[0] && r / cell < w[1]).collect();
        if sel.is_empty() {
            continue;
        }
        let rms = (sel.iter().map(|x| x.1 * x.1).sum::<f64>() / sel.len() as f64).sqrt();
        let mx = sel.iter().map(|x| x.1).fold(0.0, f64::max);
        let mr = sel.iter().map(|x| x.2).sum::<f64>() / sel.len() as f64;
        s += &format!("  [{:>6.2}, {:>8.2})  {:>5}   {:>9.2e}   {:>9.2e}   {:>+10.2e}\n", w[0], w[1].min(1e4), sel.len(), rms, mx, mr);
    }
    let all_rms = (rows.iter().map(|x| x.1 * x.1).sum::<f64>() / rows.len() as f64).sqrt();
    let all_max = rows.iter().map(|x| x.1).fold(0.0, f64::max);
    s += &format!("  all: rms {:.2e}, max {:.2e}\n", all_rms, all_max);
    let spacing = box_l / n as f64;
    s += &format!(
        "  self-force of an isolated particle (mesh CIC): rms {:.2e}, max {:.2e} in units of G m / spacing^2; pair force {}\n",
        (self_sum / self_n as f64).sqrt() / (gm / (spacing * spacing)),
        self_max / (gm / (spacing * spacing)),
        if subtract_self { "with self-force subtracted" } else { "raw (self-force included)" }
    );
    s
}

/// FoF (b = 0.2) mass function of a snapshot vs Sheth–Tormen and Tinker08, N >= n_min.
pub fn fof_check(snap: &Path, n_min: usize) -> String {
    let s = snapshot::read(snap).expect("read snapshot");
    let h = &s.h;
    let b = 0.2 * h.box_l / h.n_side as f64;
    let t = Instant::now();
    let sizes = crate::fof::fof_sizes(&s.pos, h.box_l, b);
    let tf = t.elapsed().as_secs_f64();
    let p = Params::default();
    let alpha = if h.mhm_mp > 0.0 { cosmology::wdm_alpha_for_khm(cosmology::khm_for_mass(&p, h.mhm_mp * h.m_p)) } else { 0.0 };
    let lin = Linear::new(p, alpha);
    let g = Growth::new(&p);
    let d = g.d(h.a);
    let vol = h.box_l.powi(3);
    let kf = 2.0 * PI / h.box_l;
    let mut out = format!(
        "FoF b=0.2 on {} (a={:.4}): {} groups >= 20, largest {} particles, {:.1} s\n  N range (m_p)        n_sim   dn/dlnM_sim  ST(full)   ST(k>kf)  Tinker(k>kf)  sim/ST(k>kf)  sim/T08(k>kf)\n",
        snap.display(),
        h.a,
        sizes.iter().filter(|&&c| c >= 20).count(),
        sizes.first().copied().unwrap_or(0),
        tf
    );
    // bins of 0.25 dex from n_min; Warren et al. (2006) discreteness correction N(1 - N^-0.6)
    let mut lo = n_min as f64;
    let dlog = 0.25 * std::f64::consts::LN_10;
    let sig = |m: f64, kmin: f64| lin.sigma_m(m, kmin) * d;
    while lo < sizes.first().copied().unwrap_or(0) as f64 {
        let hi = lo * dlog.exp();
        let cnt = sizes.iter().filter(|&&c| {
            let nc = c as f64 * (1.0 - (c as f64).powf(-0.6));
            nc >= lo && nc < hi
        }).count();
        if cnt == 0 {
            lo = hi;
            continue;
        }
        let mc = (lo * hi).sqrt() * h.m_p;
        let sim = cnt as f64 / vol / dlog;
        let mf = |f: &dyn Fn(f64) -> f64, kmin: f64| {
            let dl = 0.02;
            let s0 = sig(mc * (-dl as f64).exp(), kmin);
            let s1 = sig(mc * (dl as f64).exp(), kmin);
            let s = sig(mc, kmin);
            p.rho_mean() / mc * f(s) * (-(s1.ln() - s0.ln()) / (2.0 * dl))
        };
        let st_full = mf(&cosmology::f_sheth_tormen, 0.0);
        let st_box = mf(&cosmology::f_sheth_tormen, kf);
        let t_box = mf(&cosmology::f_tinker08, kf);
        out += &format!(
            "  [{:>7.0}, {:>7.0})  {:>6}   {:>10.3e}  {:>9.3e}  {:>9.3e}  {:>9.3e}     {:>6.3}       {:>6.3}\n",
            lo, hi, cnt, sim, st_full, st_box, t_box, sim / st_box, sim / t_box
        );
        lo = hi;
    }
    out
}

/// Linear growth from the pk_a*.csv files of a run: P(k_i, a) / P(k_i, a_ref) vs (D(a)/D(a_ref))²
/// for the lowest `nb` bins.
pub fn growth_check(dir: &Path, a_ref: f64, nb: usize) -> String {
    let p = Params::default();
    let g = Growth::new(&p);
    let read = |a: f64| -> Option<Vec<(f64, f64, u64)>> {
        let s = std::fs::read_to_string(dir.join(format!("pk_a{a:.4}.csv"))).ok()?;
        Some(s.lines().skip(1).filter_map(|l| {
            let v: Vec<&str> = l.split(',').collect();
            Some((v[0].parse().ok()?, v[1].parse().ok()?, v[4].parse().ok()?))
        }).collect())
    };
    let Some(r) = read(a_ref) else { return format!("no pk_a{a_ref:.4}.csv in {}", dir.display()) };
    let mut files: Vec<f64> = std::fs::read_dir(dir).unwrap().filter_map(|e| {
        let n = e.ok()?.file_name().to_string_lossy().to_string();
        n.strip_prefix("pk_a")?.strip_suffix(".csv")?.parse::<f64>().ok()
    }).collect();
    files.sort_by(|a, b| a.total_cmp(b));
    let mut s = format!("growth check in {} relative to a = {a_ref:.4}; columns: a, then per bin k: (P/P_ref)/(D/D_ref)^2 - 1\n  k (h/Mpc):", dir.display());
    for b in r.iter().take(nb) {
        s += &format!(" {:>8.4}({})", b.0, b.2);
    }
    s += "\n";
    let mut worst: f64 = 0.0;
    // v5 fix: the file tags are rounded to 4 decimals (the IC a = 1/64 is tagged 0.0156, which
    // biased D(a)/D(a_IC) by 0.16 % and the IC-referenced growth by -0.32 %). Use the exact
    // epoch: the snapshot's .json twin, or a_init from run_meta.json for the IC spectrum.
    let a_init: Option<f64> = std::fs::read_to_string(dir.join("run_meta.json")).ok().and_then(|s| {
        let i = s.find("\"a_init\":")?;
        s[i + 9..].split([',', '\n']).next()?.trim().parse().ok()
    });
    let exact = |t: f64| -> f64 {
        if let Ok(s) = std::fs::read_to_string(dir.join(format!("snap_a{t:.4}.json")))
            && let Some(i) = s.find("\"a\":")
            && let Some(v) = s[i + 4..].split([',', '\n']).next().and_then(|x| x.trim().parse::<f64>().ok())
        {
            return v;
        }
        match a_init {
            Some(ai) if format!("{ai:.4}") == format!("{t:.4}") => ai,
            _ => t,
        }
    };
    let a_ref_x = exact(a_ref);
    for a in files {
        let Some(v) = read(a) else { continue };
        let dd = (g.d(exact(a)) / g.d(a_ref_x)).powi(2);
        s += &format!("  a={a:.4}:");
        for (x, y) in v.iter().zip(&r).take(nb) {
            let dev = x.1 / y.1 / dd - 1.0;
            if a >= a_ref {
                worst = worst.max(dev.abs());
            }
            s += &format!(" {:>+12.4}", dev);
        }
        s += "\n";
    }
    s += &format!("  max |deviation| over the lowest {nb} bins for a >= a_ref: {:.4}\n", worst);
    s
}

/// Benchmark the two PM paths on a snapshot state (forces only, `reps` evaluations each) and
/// compare their mesh accelerations.
pub fn bench(snap: &Path, reps: usize) -> String {
    let s = snapshot::read(snap).expect("read snapshot");
    let st = snapshot::to_state(&s);
    let n = s.h.n_side;
    let mut out = format!("benchmark on {} (n={n}, a={:.4})\n", snap.display(), s.h.a);
    let mut grids = Vec::new();
    for mode in [PmMode::Gpu, PmMode::Cpu] {
        let mut setup = Setup::new(n, s.h.box_l, s.h.omega_m);
        setup.eps = s.h.eps;
        setup.pm_mode = mode;
        let mut sim = Sim::new(gpu::init_gpu(), setup.clone(), n.pow(3));
        sim.upload(&st);
        let _ = sim.step(0.0, 0.0, None, f64::MAX); // warm-up
        sim.timing = gpu::Timing::default();
        let t = Instant::now();
        for _ in 0..reps {
            let _ = sim.step(0.0, 0.0, None, f64::MAX);
        }
        let wall = t.elapsed().as_secs_f64() / reps as f64;
        let ti = &sim.timing;
        let r = reps as f64;
        out += &format!(
            "  {:?} PM: {:.1} ms/step total | GPU PM {:.1} ms, CPU FFT+Poisson {:.1} ms (overlapped with PP), upload {:.1} ms, PP sort {:.1} ms, PP force {:.1} ms, integrate+stats {:.1} ms\n",
            mode,
            wall * 1e3,
            ti.pm / r * 1e3,
            ti.cpu_fft / r * 1e3,
            ti.upload / r * 1e3,
            ti.pp_sort / r * 1e3,
            ti.pp_force / r * 1e3,
            ti.integrate / r * 1e3
        );
        // PM-only timing (no PP), to isolate the mesh cost
        let mut s2 = setup.clone();
        s2.pp = false;
        let mut sim2 = Sim::new(gpu::init_gpu(), s2, n.pow(3));
        sim2.upload(&st);
        let _ = sim2.step(0.0, 0.0, None, f64::MAX);
        sim2.timing = gpu::Timing::default();
        let t = Instant::now();
        for _ in 0..reps {
            let _ = sim2.step(0.0, 0.0, None, f64::MAX);
        }
        let w2 = t.elapsed().as_secs_f64() / reps as f64;
        out += &format!(
            "  {:?} PM only (no PP): {:.1} ms/step | GPU PM {:.1} ms, CPU FFT+Poisson {:.1} ms, upload {:.1} ms\n",
            mode,
            w2 * 1e3,
            sim2.timing.pm / r * 1e3,
            sim2.timing.cpu_fft / r * 1e3,
            sim2.timing.upload / r * 1e3
        );
        grids.push(sim.read_grids());
    }
    // compare GPU and CPU mesh accelerations (same density)
    let (ga, gb) = &grids[0];
    let (ca, cb) = &grids[1];
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut mx = 0.0f64;
    let mut gmax = 0.0f64;
    for i in 0..ga.len() {
        let dg = [(ga[i].re - ca[i].re) as f64, (ga[i].im - ca[i].im) as f64, (gb[i].re - cb[i].re) as f64];
        let gg = [ca[i].re as f64, ca[i].im as f64, cb[i].re as f64];
        let d2 = dg[0] * dg[0] + dg[1] * dg[1] + dg[2] * dg[2];
        let g2 = gg[0] * gg[0] + gg[1] * gg[1] + gg[2] * gg[2];
        num += d2;
        den += g2;
        mx = mx.max(d2.sqrt());
        gmax = gmax.max(g2.sqrt());
    }
    out += &format!("  GPU vs CPU mesh acceleration: rms |dg| / rms |g| = {:.2e}, max |dg| / max |g| = {:.2e}\n", (num / den).sqrt(), mx / gmax);
    out
}
