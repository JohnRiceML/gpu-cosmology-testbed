//! 3D halo and subhalo finder for `COSMO3D1` snapshots (docs/3d_check_spec.md).
//!
//! Per snapshot ([`find_catalog`]): periodic FoF (b = 0.2 x mean spacing, [`fof`]) -> per
//! group, in parallel: SPH densities, SUBFIND saddle-point candidates, iterative unbinding
//! ([`subfind`]) -> subhalo properties (exclusive bound mass, Vmax, most-bound ID, tracers)
//! and group masses (FoF, M200c and M200m about the potential minimum from all particles
//! [`grid`], central exclusive mass, inclusive mass = central + satellites), plus
//! particle-ID -> subhalo / group maps. [`tree`] links consecutive catalogues through
//! most-bound tracer particles and records peak masses; [`stream`] runs the finder
//! concurrently with the simulation.

pub mod cosmo;
pub mod cpu;
pub mod fof;
pub mod grid;
pub mod kdtree;
pub mod output;
pub mod snapshot;
pub mod stream;
pub mod subfind;
pub mod synth;
pub mod tree;

use cosmo::Cosmo;
use rayon::prelude::*;
use snapshot::{Header, Snapshot};
use std::time::Instant;

pub const NONE: u32 = u32::MAX;

/// Finder parameters (defaults are the production choices).
#[derive(Clone, Debug)]
pub struct Params {
    /// FoF linking length in units of the mean interparticle spacing L / N^(1/3).
    pub link_b: f64,
    /// Minimum particles of a bound subhalo and of a FoF group.
    pub n_min: usize,
    /// Neighbours of the SPH density estimate.
    pub k_dens: usize,
    /// Neighbours searched for the two nearest denser particles (saddle points).
    pub n_ngb: usize,
    /// Barnes-Hut opening angle for the unbinding potential.
    pub theta: f64,
    /// Sets of at most this many particles use the exact direct-sum potential.
    pub direct_max: usize,
    /// At most this fraction of a candidate is removed per unbinding iteration.
    pub max_unbind_frac: f64,
    /// Most-bound particle IDs stored per subhalo (tracking and matching).
    pub n_tracers: usize,
    /// Include the Hubble flow H a dx in relative velocities (always true in production).
    pub hubble_flow: bool,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            link_b: 0.2,
            n_min: 20,
            k_dens: 32,
            n_ngb: 20,
            theta: 0.5,
            direct_max: 4096,
            max_unbind_frac: 0.25,
            n_tracers: 20,
            hubble_flow: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SubRecord {
    pub group: u32,
    pub is_central: bool,
    /// Exclusive bound particle number.
    pub n_bound: u32,
    /// Minimum-potential member (SUBFIND position), comoving Mpc/h in [0, L).
    pub pos: [f64; 3],
    /// Mean peculiar velocity of the bound members, km/s.
    pub vel: [f64; 3],
    /// Max circular velocity sqrt(G M(<r) / (a r)) over member radii r >= eps, km/s.
    pub vmax: f64,
    /// Radius of vmax, comoving Mpc/h.
    pub rmax: f64,
    /// Median member radius, comoving Mpc/h.
    pub r_half: f64,
    pub most_bound_id: u32,
    /// IDs of the most-bound particles, most bound first.
    pub tracers: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct GroupRecord {
    pub n_fof: u32,
    /// Index of the central subhalo in `Catalog::subs`, or NONE.
    pub central: u32,
    pub n_sub: u32,
    /// Centre: central's potential minimum, else the FoF centre of mass.
    pub pos: [f64; 3],
    pub m_excl_central: u32,
    /// Bound particles of all subhaloes of the group (central + satellites).
    pub m_incl: u32,
    /// Spherical overdensities about `pos` from all particles, in particles; radii comoving Mpc/h.
    pub m200c: u64,
    pub r200c: f64,
    pub m200m: u64,
    pub r200m: f64,
}

#[derive(Clone, Debug, Default)]
pub struct Timings {
    pub read_s: f64,
    pub fof_s: f64,
    pub grid_s: f64,
    pub subfind_s: f64,
    pub assemble_s: f64,
    pub write_s: f64,
    pub cpu_s: f64,
    pub wall_s: f64,
}

pub struct Catalog {
    pub header: Header,
    pub subs: Vec<SubRecord>,
    pub groups: Vec<GroupRecord>,
    /// Particle ID -> subhalo index (NONE if not bound to any subhalo).
    pub sub_of_id: Vec<u32>,
    /// Particle ID -> FoF group index (NONE if not in a group of >= n_min).
    pub group_of_id: Vec<u32>,
    pub n_grouped: u64,
    pub timings: Timings,
}

#[inline]
fn wrap(x: f64, l: f64) -> f64 {
    let y = x.rem_euclid(l);
    if y >= l { 0.0 } else { y }
}

struct GroupOut {
    subs: Vec<(SubRecord, Vec<u32>)>,
    group: GroupRecord,
}

fn process_group(
    members: &[u32],
    snap: &Snapshot,
    cosmo: &Cosmo,
    params: &Params,
    grid: &grid::Grid,
    g: u32,
) -> GroupOut {
    let (pos, vel, ids) = (&snap.pos, &snap.vel, &snap.ids);
    let l = cosmo.box_size;
    let half = 0.5 * l;
    let r0 = pos[members[0] as usize];
    let r0 = [r0[0] as f64, r0[1] as f64, r0[2] as f64];
    let unwrap = |d: f64| {
        if d > half {
            d - l
        } else if d < -half {
            d + l
        } else {
            d
        }
    };
    let lpos: Vec<[f32; 3]> = members
        .iter()
        .map(|&i| {
            let p = pos[i as usize];
            [unwrap(p[0] as f64 - r0[0]) as f32, unwrap(p[1] as f64 - r0[1]) as f32, unwrap(p[2] as f64 - r0[2]) as f32]
        })
        .collect();
    let lvel: Vec<[f32; 3]> = members.iter().map(|&i| vel[i as usize]).collect();
    let local = subfind::find_in_group(&lpos, &lvel, cosmo, params);
    let gl = |q: [f32; 3]| [wrap(r0[0] + q[0] as f64, l), wrap(r0[1] + q[1] as f64, l), wrap(r0[2] + q[2] as f64, l)];
    let a = cosmo.a;
    let mut subs = Vec::with_capacity(local.len());
    for (k, s) in local.iter().enumerate() {
        let n = s.members.len();
        let c = lpos[s.centre as usize];
        let mut vb = [0.0f64; 3];
        let mut radii: Vec<f64> = Vec::with_capacity(n);
        for &i in &s.members {
            let (p, v) = (lpos[i as usize], lvel[i as usize]);
            for d in 0..3 {
                vb[d] += v[d] as f64;
            }
            radii.push(
                ((p[0] - c[0]) as f64).powi(2) + ((p[1] - c[1]) as f64).powi(2) + ((p[2] - c[2]) as f64).powi(2),
            );
        }
        for v in vb.iter_mut() {
            *v /= n as f64;
        }
        radii.sort_unstable_by(f64::total_cmp);
        for r in radii.iter_mut() {
            *r = r.sqrt();
        }
        let (mut vmax2, mut rmax) = (0.0f64, 0.0f64);
        for (j, &r) in radii.iter().enumerate() {
            if r >= cosmo.eps.max(1e-12) {
                let v2 = cosmo::G * cosmo.mp * (j + 1) as f64 / (a * r);
                if v2 > vmax2 {
                    vmax2 = v2;
                    rmax = r;
                }
            }
        }
        let rec = SubRecord {
            group: g,
            is_central: k == 0,
            n_bound: n as u32,
            pos: gl(c),
            vel: vb,
            vmax: vmax2.sqrt(),
            rmax,
            r_half: radii[(n - 1) / 2],
            most_bound_id: ids[members[s.members[0] as usize] as usize],
            tracers: s.members.iter().take(params.n_tracers).map(|&i| ids[members[i as usize] as usize]).collect(),
        };
        let global: Vec<u32> = s.members.iter().map(|&i| members[i as usize]).collect();
        subs.push((rec, global));
    }
    let centre_local: [f32; 3] = match local.first() {
        Some(s) => lpos[s.centre as usize],
        None => {
            let mut c = [0.0f64; 3];
            for p in &lpos {
                for d in 0..3 {
                    c[d] += p[d] as f64;
                }
            }
            let nn = lpos.len() as f64;
            [(c[0] / nn) as f32, (c[1] / nn) as f32, (c[2] / nn) as f32]
        }
    };
    let centre = gl(centre_local);
    // SO masses (comoving number-density thresholds)
    let nbar = cosmo.n_total as f64 / l.powi(3);
    let n_c = 200.0 * cosmo.rho_crit() * a * a * a / cosmo.mp;
    let n_m = 200.0 * nbar;
    let guess = |nt: f64| (1.5 * (3.0 * members.len() as f64 / (4.0 * std::f64::consts::PI * nt)).cbrt()).max(2.0 * cosmo.spacing());
    let (m200c, r200c) = grid.so(centre, n_c, guess(n_c));
    let (m200m, r200m) = grid.so(centre, n_m, guess(n_m));
    let m_incl = local.iter().map(|s| s.members.len() as u32).sum();
    GroupOut {
        group: GroupRecord {
            n_fof: members.len() as u32,
            central: NONE,
            n_sub: local.len() as u32,
            pos: centre,
            m_excl_central: local.first().map_or(0, |s| s.members.len() as u32),
            m_incl,
            m200c,
            r200c,
            m200m,
            r200m,
        },
        subs,
    }
}

/// Find all groups and subhaloes of one snapshot.
pub fn find_catalog(snap: &Snapshot, params: &Params) -> Catalog {
    let cosmo = Cosmo::from_header(&snap.header);
    let np = snap.pos.len();
    let t0 = Instant::now();
    let link = params.link_b * cosmo.spacing();
    let groups = fof::fof(&snap.pos, cosmo.box_size, link, params.n_min);
    let fof_s = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let ng = ((cosmo.n_total as f64).cbrt() / 2.0).round().clamp(1.0, 256.0) as usize;
    let grid = grid::Grid::build(&snap.pos, cosmo.box_size, ng);
    let grid_s = t1.elapsed().as_secs_f64();
    let t2 = Instant::now();
    let outs: Vec<GroupOut> = (0..groups.len())
        .into_par_iter()
        .with_max_len(1)
        .map(|g| process_group(groups.group(g), snap, &cosmo, params, &grid, g as u32))
        .collect();
    let subfind_s = t2.elapsed().as_secs_f64();
    let t3 = Instant::now();
    let nid = snap.header.n as usize;
    let mut sub_of_id = vec![NONE; nid];
    let mut group_of_id = vec![NONE; nid];
    let mut subs = Vec::new();
    let mut grs = Vec::with_capacity(outs.len());
    for (g, out) in outs.into_iter().enumerate() {
        for &i in groups.group(g) {
            group_of_id[snap.ids[i as usize] as usize] = g as u32;
        }
        let mut gr = out.group;
        for (k, (rec, global)) in out.subs.into_iter().enumerate() {
            let id = subs.len() as u32;
            if k == 0 {
                gr.central = id;
            }
            for i in global {
                sub_of_id[snap.ids[i as usize] as usize] = id;
            }
            subs.push(rec);
        }
        grs.push(gr);
    }
    let _ = np;
    Catalog {
        header: snap.header.clone(),
        subs,
        groups: grs,
        sub_of_id,
        group_of_id,
        n_grouped: groups.members.len() as u64,
        timings: Timings { fof_s, grid_s, subfind_s, assemble_s: t3.elapsed().as_secs_f64(), ..Default::default() },
    }
}

#[cfg(test)]
mod tests;
