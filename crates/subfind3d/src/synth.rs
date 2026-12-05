//! Synthetic particle sets with known answers (tests and the `synth` subcommand):
//! Plummer spheres sampled from their isotropic distribution function (Aarseth, Henon &
//! Wielen 1974), NFW haloes from the inverse mass profile, uniform backgrounds, and a writer
//! of small `COSMO3D1` snapshot series.

use crate::cosmo::G;
use crate::snapshot::{Header, Snapshot};

/// SplitMix64 generator (deterministic, dependency-free).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in (0, 1).
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    pub fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
    pub fn unit_vector(&mut self) -> [f64; 3] {
        let z = 2.0 * self.uniform() - 1.0;
        let ph = 2.0 * std::f64::consts::PI * self.uniform();
        let s = (1.0 - z * z).sqrt();
        [s * ph.cos(), s * ph.sin(), z]
    }
}

/// A particle set: positions relative to some centre (physical = comoving at a = 1) and
/// internal velocities (km/s).
#[derive(Clone, Debug, Default)]
pub struct Set {
    pub pos: Vec<[f64; 3]>,
    pub vel: Vec<[f64; 3]>,
}

/// Plummer sphere of `n` particles, total (untruncated) mass `m_tot` (Msun/h), scale `b`
/// (Mpc/h), radii truncated at `r_max`. Positions and velocities are physical.
pub fn plummer(n: usize, m_tot: f64, b: f64, r_max: f64, rng: &mut Rng) -> Set {
    let mut s = Set::default();
    let vscale = (G * m_tot / b).sqrt();
    while s.pos.len() < n {
        let x = rng.uniform();
        let r = b / (x.powf(-2.0 / 3.0) - 1.0).sqrt();
        if !(r.is_finite() && r < r_max) {
            continue;
        }
        let q = loop {
            let q = rng.uniform();
            let y = 0.1 * rng.uniform();
            if y < q * q * (1.0 - q * q).powf(3.5) {
                break q;
            }
        };
        let vesc = std::f64::consts::SQRT_2 * vscale * (1.0 + r * r / (b * b)).powf(-0.25);
        let (u, w) = (rng.unit_vector(), rng.unit_vector());
        s.pos.push([r * u[0], r * u[1], r * u[2]]);
        s.vel.push([q * vesc * w[0], q * vesc * w[1], q * vesc * w[2]]);
    }
    s
}

fn mu(x: f64) -> f64 {
    (1.0 + x).ln() - x / (1.0 + x)
}

/// Cold NFW halo: `n200` particles inside r200, concentration `c`, radii out to `trunc * r200`
/// (so the total is n200 * mu(trunc c) / mu(c)). Zero internal velocities.
pub fn nfw(n200: usize, c: f64, r200: f64, trunc: f64, rng: &mut Rng) -> Set {
    let rs = r200 / c;
    let n_tot = (n200 as f64 * mu(trunc * c) / mu(c)).round() as usize;
    let mut s = Set::default();
    let mmax = mu(trunc * c);
    for _ in 0..n_tot {
        let t = rng.uniform() * mmax;
        let (mut lo, mut hi) = (0.0f64, trunc * c);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if mu(mid) < t {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let r = 0.5 * (lo + hi) * rs;
        let u = rng.unit_vector();
        s.pos.push([r * u[0], r * u[1], r * u[2]]);
        s.vel.push([0.0; 3]);
    }
    s
}

/// Builder of a snapshot: add sets at centres with bulk velocities; `finish` pads with a
/// uniform background to the next cube `n_side^3`, applies periodic wrapping, converts to the
/// snapshot conventions (comoving positions x = r/a; peculiar velocity = internal + bulk -
/// H a dx, so the relative velocity including the Hubble flow equals the internal velocity)
/// and shuffles the file order of the IDs.
pub struct Builder {
    pub header: Header,
    pub pos: Vec<[f64; 3]>,
    pub vel: Vec<[f64; 3]>,
}

impl Builder {
    pub fn new(box_size: f64, a: f64, mp: f64, eps: f64) -> Builder {
        Builder {
            header: Header {
                version: 1,
                box_size,
                a,
                omega_m: 0.3,
                omega_l: 0.7,
                h: 0.7,
                particle_mass: mp,
                softening: eps,
                seed: 1,
                ..Default::default()
            },
            pos: Vec::new(),
            vel: Vec::new(),
        }
    }

    pub fn hubble(&self) -> f64 {
        let a = self.header.a;
        100.0 * (0.3 / (a * a * a) + 0.7f64).sqrt()
    }

    /// Add a set at comoving centre `c` with bulk peculiar velocity `vb`; `virialised`
    /// subtracts the Hubble flow about the centre.
    pub fn add(&mut self, s: &Set, c: [f64; 3], vb: [f64; 3], virialised: bool) {
        let a = self.header.a;
        let ha = self.hubble() * a * virialised as u8 as f64;
        for (p, v) in s.pos.iter().zip(&s.vel) {
            let dx = [p[0] / a, p[1] / a, p[2] / a];
            self.pos.push([c[0] + dx[0], c[1] + dx[1], c[2] + dx[2]]);
            self.vel.push([v[0] + vb[0] - ha * dx[0], v[1] + vb[1] - ha * dx[1], v[2] + vb[2] - ha * dx[2]]);
        }
    }

    /// Uniform background of `n` particles with isotropic Gaussian peculiar velocities of
    /// 1D dispersion `sigma` (0 = at rest in comoving coordinates, i.e. on the Hubble flow).
    pub fn add_uniform(&mut self, n: usize, sigma: f64, rng: &mut Rng) {
        let l = self.header.box_size;
        for _ in 0..n {
            self.pos.push([rng.uniform() * l, rng.uniform() * l, rng.uniform() * l]);
            self.vel.push([sigma * rng.normal(), sigma * rng.normal(), sigma * rng.normal()]);
        }
    }

    /// Pad to the next cube with background (dispersion `sigma`), shuffle, build the snapshot.
    /// Particle IDs are the indices in insertion order (padding last).
    pub fn finish(mut self, sigma: f64, rng: &mut Rng) -> Snapshot {
        let n0 = self.pos.len();
        let mut ns = (n0 as f64).cbrt().ceil() as u32;
        while (ns as usize).pow(3) < n0 {
            ns += 1;
        }
        let n = (ns as usize).pow(3);
        self.add_uniform(n - n0, sigma, rng);
        let l = self.header.box_size;
        let mut order: Vec<u32> = (0..n as u32).collect();
        for i in (1..n).rev() {
            let j = (rng.next_u64() % (i as u64 + 1)) as usize;
            order.swap(i, j);
        }
        let w = |x: f64| {
            let y = x.rem_euclid(l);
            (if y >= l { 0.0 } else { y }) as f32
        };
        let mut h = self.header.clone();
        h.n_side = ns;
        h.n = n as u64;
        Snapshot {
            header: h,
            ids: order.clone(),
            pos: order.iter().map(|&i| {
                let p = self.pos[i as usize];
                [w(p[0]), w(p[1]), w(p[2])]
            }).collect(),
            vel: order.iter().map(|&i| {
                let v = self.vel[i as usize];
                [v[0] as f32, v[1] as f32, v[2] as f32]
            }).collect(),
        }
    }
}

/// A small synthetic series (written to `dir`): three Plummer clumps in a 32^3-ish box at
/// a = 0.25, 0.5, 0.75, 1.0; clump B falls into clump A and merges by a = 1, clump C stays
/// isolated. The same rng seed gives the same internal structure in every snapshot, so the
/// same particle IDs are the most bound ones throughout.
pub fn write_series(dir: &std::path::Path, seed: u64) -> std::io::Result<Vec<std::path::PathBuf>> {
    std::fs::create_dir_all(dir)?;
    let mut out = Vec::new();
    let l = 8.0;
    let mp = 1e9;
    let a_list = [0.25, 0.5, 0.75, 1.0];
    for (k, &a) in a_list.iter().enumerate() {
        let mut rng = Rng::new(seed);
        let host = plummer(6000, 6e12, 0.08, 0.8, &mut rng);
        let sat = plummer(1500, 1.5e12, 0.03, 0.3, &mut rng);
        let iso = plummer(2500, 2.5e12, 0.05, 0.5, &mut rng);
        let mut b = Builder::new(l, a, mp, 0.005);
        let ca = [3.0, 3.0, 3.0];
        b.add(&host, ca, [0.0; 3], true);
        // satellite approaches the host; at a = 1 it is placed at the host centre (merged)
        let d = [1.2, 0.6, 0.25, 0.0][k];
        if d > 0.0 {
            b.add(&sat, [ca[0] + d, ca[1], ca[2]], [-200.0, 150.0, 0.0], true);
        } else {
            b.add(&sat, ca, [0.0; 3], true);
        }
        b.add(&iso, [6.5, 6.5, 1.0], [50.0, 0.0, 0.0], true);
        let mut rng_bg = Rng::new(seed ^ (k as u64 + 77));
        let snap = b.finish(0.0, &mut rng_bg);
        out.push(snap.write(dir)?);
    }
    Ok(out)
}

/// A clustered benchmark box (`n_side^3` particles, L = 20 Mpc/h, LCDM particle mass at
/// a = 1): about half of the particles in NFW haloes (c = 8) drawn from dN/dM ~ M^-1.9
/// between 20 and 2e5 particles, each with up to 10% of its mass in NFW subhaloes, isotropic
/// Gaussian velocities with sigma^2 = G M200 / (2 R200), the rest uniform. For timing only.
pub fn clustered(n_side: u32, seed: u64) -> Snapshot {
    let mut rng = Rng::new(seed);
    let l = 20.0;
    let n = (n_side as usize).pow(3);
    let rho_c = 2.775e11;
    let mp = 0.3 * rho_c * l * l * l / n as f64;
    let mut b = Builder::new(l, 1.0, mp, 0.02 * l / n_side as f64);
    let target = n / 2;
    let (m_lo, m_hi, slope) = (20.0f64, 2.0e5f64, -0.9f64);
    let mut placed = 0usize;
    let add_halo = |b: &mut Builder, rng: &mut Rng, np: usize, c: [f64; 3], vb: [f64; 3]| {
        let m = np as f64 * mp;
        let r200 = (3.0 * m / (4.0 * std::f64::consts::PI * 200.0 * rho_c)).cbrt();
        let mut h = nfw(np, 8.0, r200, 1.0, rng);
        let sig = (G * m / (2.0 * r200)).sqrt();
        for v in h.vel.iter_mut() {
            *v = [sig * rng.normal(), sig * rng.normal(), sig * rng.normal()];
        }
        b.add(&h, c, vb, true);
        (r200, sig)
    };
    while placed < target {
        // inverse CDF of M^(slope - 1) between m_lo and m_hi
        let u = rng.uniform();
        let (a0, a1) = (m_lo.powf(slope), m_hi.powf(slope));
        let np = ((a0 + u * (a1 - a0)).powf(1.0 / slope)) as usize;
        let c = [rng.uniform() * l, rng.uniform() * l, rng.uniform() * l];
        let vb = [300.0 * rng.normal(), 300.0 * rng.normal(), 300.0 * rng.normal()];
        let n_sub_mass = if np > 2000 { np / 10 } else { 0 };
        let (r200, sig) = add_halo(&mut b, &mut rng, np - n_sub_mass, c, vb);
        let mut left = n_sub_mass;
        while left >= 50 {
            let ns = ((left as f64) * rng.uniform().max(0.05)) as usize;
            let ns = ns.max(50).min(left);
            let d = r200 * (0.2 + 0.8 * rng.uniform());
            let u3 = rng.unit_vector();
            let cs = [c[0] + d * u3[0], c[1] + d * u3[1], c[2] + d * u3[2]];
            let vs = [vb[0] + sig * rng.normal(), vb[1] + sig * rng.normal(), vb[2] + sig * rng.normal()];
            add_halo(&mut b, &mut rng, ns, cs, vs);
            left -= ns;
        }
        placed = b.pos.len();
    }
    // trim to n (the builder pads to a cube; keep exactly n_side^3)
    b.pos.truncate(n);
    b.vel.truncate(n);
    let fill = n - b.pos.len();
    b.add_uniform(fill, 100.0, &mut rng);
    b.finish(100.0, &mut rng)
}

/// A synthetic CDM/"WDM" suite for testing the analysis plumbing (two snapshots, a = 0.5 and
/// 1.0, 64^3 particles, L = 20 Mpc/h). Objects: 20 hosts (1500-6000 particles), each with 3
/// satellites (160-800) that sit at 3 R200 outside the host at a = 0.5 and at 0.5 R200 inside it
/// at a = 1, and 100 isolated field haloes (160-2000). Every object has `round(n * mass_factor)`
/// particles, NFW (c = 8) with virial-ish Gaussian velocities; object k owns a block of particle
/// IDs and its particles are placed in order of increasing radius, so the innermost (most
/// bound) IDs are the same in runs with different mass factors. Header M_hm = `mhm`.
pub fn write_suite(dir: &std::path::Path, seed: u64, mass_factor: f64, mhm: f64) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let n_side = 64u32;
    let n = (n_side as usize).pow(3);
    let l = 20.0;
    let rho_c = 2.775e11;
    let mp = 0.3 * rho_c * l * l * l / n as f64;
    let f_max = 1.6;
    // object list: (n particles at factor 1, kind 0 host/1 sat/2 field, host index, position)
    let mut rng = Rng::new(seed);
    struct Obj {
        n: usize,
        host: Option<usize>,
        c: [f64; 3],
        dir: [f64; 3],
        vb: [f64; 3],
    }
    let mut objs: Vec<Obj> = Vec::new();
    let logu = |rng: &mut Rng, lo: f64, hi: f64| (lo.ln() + rng.uniform() * (hi / lo).ln()).exp() as usize;
    for _ in 0..20 {
        let c = [rng.uniform() * l, rng.uniform() * l, rng.uniform() * l];
        let h = objs.len();
        objs.push(Obj { n: logu(&mut rng, 1500.0, 6000.0), host: None, c, dir: [0.0; 3], vb: [0.0; 3] });
        for _ in 0..3 {
            let d = rng.unit_vector();
            let vb = [150.0 * rng.normal(), 150.0 * rng.normal(), 150.0 * rng.normal()];
            objs.push(Obj { n: logu(&mut rng, 160.0, 800.0), host: Some(h), c, dir: d, vb });
        }
    }
    for _ in 0..100 {
        let c = [rng.uniform() * l, rng.uniform() * l, rng.uniform() * l];
        objs.push(Obj { n: logu(&mut rng, 160.0, 2000.0), host: None, c, dir: [0.0; 3], vb: [0.0; 3] });
    }
    let total_blocks: usize = objs.iter().map(|o| (o.n as f64 * f_max).ceil() as usize).sum();
    assert!(total_blocks < n, "synthetic suite does not fit");
    let r200_of = |np: usize| (3.0 * np as f64 * mp / (4.0 * std::f64::consts::PI * 200.0 * rho_c)).cbrt();
    for &a in &[0.5f64, 1.0] {
        let mut pos = vec![[0.0f32; 3]; n];
        let mut vel = vec![[0.0f32; 3]; n];
        let mut used = vec![false; n];
        let mut start = 0usize;
        let hub = 100.0 * (0.3 / (a * a * a) + 0.7f64).sqrt();
        let w = |x: f64| {
            let y = x.rem_euclid(l);
            (if y >= l { 0.0 } else { y }) as f32
        };
        for (k, o) in objs.iter().enumerate() {
            let mut r2 = Rng::new(seed.wrapping_mul(1000003).wrapping_add(k as u64));
            let np = (o.n as f64 * mass_factor).round() as usize;
            let m = np as f64 * mp;
            let r200 = r200_of(np);
            let mut h = nfw(np, 8.0, r200, 1.0, &mut r2);
            h.pos.sort_by(|p, q| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).total_cmp(&(q[0] * q[0] + q[1] * q[1] + q[2] * q[2])));
            let sig = (G * m / (2.0 * r200)).sqrt();
            let centre = match o.host {
                None => o.c,
                Some(hi) => {
                    let rh = r200_of((objs[hi].n as f64 * mass_factor).round() as usize);
                    let d = if a < 0.75 { 3.0 * rh / a } else { 0.5 * rh / a };
                    [o.c[0] + d * o.dir[0], o.c[1] + d * o.dir[1], o.c[2] + d * o.dir[2]]
                }
            };
            for (j, p) in h.pos.iter().enumerate() {
                let id = start + j;
                let dx = [p[0] / a, p[1] / a, p[2] / a];
                pos[id] = [w(centre[0] + dx[0]), w(centre[1] + dx[1]), w(centre[2] + dx[2])];
                let v = [sig * r2.normal(), sig * r2.normal(), sig * r2.normal()];
                vel[id] = [
                    (v[0] + o.vb[0] - hub * a * dx[0]) as f32,
                    (v[1] + o.vb[1] - hub * a * dx[1]) as f32,
                    (v[2] + o.vb[2] - hub * a * dx[2]) as f32,
                ];
                used[id] = true;
            }
            start += (o.n as f64 * f_max).ceil() as usize;
        }
        let mut rb = Rng::new(seed ^ 0xABCDEF);
        for id in 0..n {
            if !used[id] {
                pos[id] = [w(rb.uniform() * l), w(rb.uniform() * l), w(rb.uniform() * l)];
            }
        }
        let header = Header {
            version: 1,
            n_side,
            n: n as u64,
            box_size: l,
            a,
            omega_m: 0.3,
            omega_l: 0.7,
            h: 0.7,
            particle_mass: mp,
            softening: 0.02 * l / n_side as f64,
            seed,
            m_hm: mhm,
            step: 0,
        };
        Snapshot { header, ids: (0..n as u32).collect(), pos, vel }.write(dir)?;
    }
    Ok(())
}
