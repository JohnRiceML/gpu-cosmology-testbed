//! SUBFIND (Springel et al. 2001) for one 3D FoF group ("SUBFIND-lite").
//!
//! 1. **Density**: SPH estimate from the `k_dens` (= 32) nearest group members:
//!    `rho_i = sum_j m W(r_ij, h_i)`, `h_i` = distance to the `k_dens`-th neighbour, cubic
//!    spline `W = 8/(pi h^3) {1 - 6q^2 + 6q^3 (q < 1/2); 2(1-q)^3 (q < 1)}`, `q = r/h`.
//! 2. **Candidates** (saddle points): particles in order of decreasing density; for each, the
//!    two nearest *denser* particles among its `n_ngb` (= 20) nearest neighbours decide:
//!    none -> new subgroup (local density maximum); one, or both in the same subgroup -> join
//!    it; two different subgroups -> saddle point: the smaller subgroup is recorded as a
//!    candidate (if >= `n_min` members) and merged into the larger, the particle joins. The
//!    subgroups left at the end are recorded too, and if the neighbour graph is not connected
//!    the whole group is the final (background) candidate. The candidates form a laminar
//!    (nested-or-disjoint) family.
//! 3. **Unbinding**, smallest candidates first: each keeps the particles not already claimed
//!    by an accepted smaller subhalo, then iteratively: potential of the current set
//!    (Plummer-softened, direct sum for n <= `direct_max`, else Barnes-Hut with opening angle
//!    `theta`), centre = potential minimum, bulk velocity = mean peculiar velocity, energy
//!    `E_i = 1/2 |v_i - v_bar + H a (x_i - x_c)|^2 + Phi_i` in physical units (see `cosmo`),
//!    remove E > 0 (at most `max_unbind_frac` of the set per iteration, most unbound first),
//!    until nothing is removed. Accepted if >= `n_min` particles stay bound; its particles are
//!    then claimed. Because the family is laminar, candidates are processed in *levels*
//!    (level = 1 + max level of the candidates nested inside), in parallel within a level;
//!    this gives exactly the result of the sequential smallest-first order.
//! 4. The largest accepted subhalo is the central; the rest are satellites.

use crate::Params;
use crate::cosmo::{Cosmo, G};
use crate::kdtree::{KdTree, inv_dist_sum_direct};
use rayon::prelude::*;

const NONE: u32 = u32::MAX;

#[derive(Clone, Debug)]
pub struct LocalSub {
    /// Group-local indices, most bound first.
    pub members: Vec<u32>,
    pub energy: Vec<f64>,
    /// Group-local index of the minimum-potential member.
    pub centre: u32,
}

/// SPH densities (arbitrary normalisation: mass 1 per particle) and `n_ngb` nearest-neighbour
/// lists (flat, NONE-padded).
pub fn densities(tree: &KdTree, pos: &[[f32; 3]], k_dens: usize, n_ngb: usize) -> (Vec<f32>, Vec<u32>) {
    let n = pos.len();
    let k = k_dens.max(n_ngb + 1).min(n);
    let mut ngb = vec![NONE; n * n_ngb];
    let rho: Vec<f32> = ngb
        .par_chunks_mut(n_ngb)
        .enumerate()
        .with_min_len(64)
        .map_init(
            || (Vec::with_capacity(k + 1), Vec::new()),
            |(out, stack), (i, nl)| {
                tree.knn(pos[i], k, out, stack);
                let kd = k_dens.min(out.len());
                let h2 = out[kd - 1].0.max(1e-20);
                let h = h2.sqrt();
                let norm = 8.0 / (std::f32::consts::PI * h2 * h);
                let mut rho = 0.0f32;
                for &(d2, _) in out.iter().take(kd) {
                    let q = d2.sqrt() / h;
                    let w = if q < 0.5 {
                        1.0 - 6.0 * q * q + 6.0 * q * q * q
                    } else if q < 1.0 {
                        2.0 * (1.0 - q).powi(3)
                    } else {
                        0.0
                    };
                    rho += norm * w;
                }
                let mut c = 0;
                for &(_, j) in out.iter() {
                    if j as usize != i && c < n_ngb {
                        nl[c] = j;
                        c += 1;
                    }
                }
                rho
            },
        )
        .collect();
    (rho, ngb)
}

/// Step 2: nested subhalo candidates (group-local member lists).
pub fn candidates(rho: &[f32], ngb: &[u32], n_ngb: usize, n_min: usize) -> Vec<Vec<u32>> {
    let n = rho.len();
    let mut order: Vec<u32> = (0..n as u32).collect();
    order.par_sort_unstable_by(|&a, &b| rho[b as usize].total_cmp(&rho[a as usize]).then(a.cmp(&b)));
    let mut rank = vec![0u32; n];
    for (r, &i) in order.iter().enumerate() {
        rank[i as usize] = r as u32;
    }
    let mut head = vec![NONE; n];
    let mut next = vec![NONE; n];
    let mut tail = vec![NONE; n];
    let mut len = vec![0u32; n];
    let mut cands: Vec<Vec<u32>> = Vec::new();
    let collect = |h: u32, next: &[u32]| {
        let mut v = Vec::new();
        let mut p = h;
        while p != NONE {
            v.push(p);
            p = next[p as usize];
        }
        v
    };
    for &i in &order {
        let iu = i as usize;
        let r = rank[iu];
        let mut denser = [NONE; 2];
        let mut nd = 0;
        for &j in &ngb[iu * n_ngb..(iu + 1) * n_ngb] {
            if j == NONE {
                break;
            }
            if rank[j as usize] < r {
                denser[nd] = j;
                nd += 1;
                if nd == 2 {
                    break;
                }
            }
        }
        let target = match nd {
            0 => {
                head[iu] = i;
                tail[iu] = i;
                len[iu] = 1;
                continue;
            }
            1 => head[denser[0] as usize],
            _ => {
                let (ha, hb) = (head[denser[0] as usize], head[denser[1] as usize]);
                if ha == hb {
                    ha
                } else {
                    let (big, small) = if (len[ha as usize], hb) >= (len[hb as usize], ha) { (ha, hb) } else { (hb, ha) };
                    if len[small as usize] as usize >= n_min {
                        cands.push(collect(small, &next));
                    }
                    let mut p = small;
                    while p != NONE {
                        head[p as usize] = big;
                        p = next[p as usize];
                    }
                    next[tail[big as usize] as usize] = small;
                    tail[big as usize] = tail[small as usize];
                    len[big as usize] += len[small as usize];
                    big
                }
            }
        };
        let tu = target as usize;
        head[iu] = target;
        next[tail[tu] as usize] = i;
        tail[tu] = i;
        len[tu] += 1;
    }
    let mut tops = 0;
    for i in 0..n {
        if head[i] == i as u32 {
            tops += 1;
            if len[i] as usize >= n_min {
                cands.push(collect(i as u32, &next));
            }
        }
    }
    if tops > 1 {
        cands.push((0..n as u32).collect());
    }
    cands
}

/// Unit-mass softened potential sums S_i = sum_{j != i} 1/sqrt(r_ij^2 + eps^2) (comoving).
pub fn inv_dist(p: &[[f32; 3]], eps2: f64, params: &Params) -> Vec<f64> {
    if p.len() <= params.direct_max {
        inv_dist_sum_direct(p, eps2)
    } else {
        KdTree::build(p).inv_dist_sum(eps2, params.theta)
    }
}

/// Step 3 for one candidate: iterative unbinding. Returns bound members sorted by energy.
pub fn unbind(set: Vec<u32>, pos: &[[f32; 3]], vel: &[[f32; 3]], cosmo: &Cosmo, params: &Params) -> Option<LocalSub> {
    let mut cur = set;
    if cur.len() < params.n_min {
        return None;
    }
    let a = cosmo.a;
    let eps2 = cosmo.eps * cosmo.eps;
    let gm_a = G * cosmo.mp / a;
    let ha = cosmo.hubble() * a * params.hubble_flow as u8 as f64;
    let mut energy: Vec<f64>;
    let mut centre;
    loop {
        let n = cur.len();
        let p: Vec<[f32; 3]> = cur.iter().map(|&i| pos[i as usize]).collect();
        let s = inv_dist(&p, eps2, params);
        let c = (0..n).max_by(|&x, &y| s[x].total_cmp(&s[y]).then(y.cmp(&x))).unwrap();
        centre = cur[c];
        let xc = p[c];
        let mut vb = [0.0f64; 3];
        for &i in &cur {
            let v = vel[i as usize];
            for k in 0..3 {
                vb[k] += v[k] as f64;
            }
        }
        for v in vb.iter_mut() {
            *v /= n as f64;
        }
        energy = cur
            .iter()
            .enumerate()
            .map(|(k, &i)| {
                let v = vel[i as usize];
                let mut ke = 0.0;
                for d in 0..3 {
                    let u = v[d] as f64 - vb[d] + ha * (p[k][d] as f64 - xc[d] as f64);
                    ke += u * u;
                }
                0.5 * ke - gm_a * s[k]
            })
            .collect();
        let unbound = energy.iter().filter(|&&e| e > 0.0).count();
        if unbound == 0 {
            break;
        }
        let cap = ((params.max_unbind_frac * n as f64) as usize).max(1);
        let keep: Vec<bool> = if unbound <= cap {
            energy.iter().map(|&e| e <= 0.0).collect()
        } else {
            let mut by_e: Vec<usize> = (0..n).collect();
            by_e.sort_unstable_by(|&x, &y| energy[y].total_cmp(&energy[x]).then(x.cmp(&y)));
            let mut keep = vec![true; n];
            for &k in &by_e[..cap] {
                keep[k] = false;
            }
            keep
        };
        cur = cur.iter().zip(&keep).filter(|(_, k)| **k).map(|(&i, _)| i).collect();
        if cur.len() < params.n_min {
            return None;
        }
    }
    let mut idx: Vec<usize> = (0..cur.len()).collect();
    idx.sort_unstable_by(|&x, &y| energy[x].total_cmp(&energy[y]).then(cur[x].cmp(&cur[y])));
    Some(LocalSub { members: idx.iter().map(|&k| cur[k]).collect(), energy: idx.iter().map(|&k| energy[k]).collect(), centre })
}

/// Steps 1-4 for one group in local (unwrapped) comoving coordinates. Returns the accepted
/// subhaloes, central (largest) first, then satellites by decreasing size.
pub fn find_in_group(pos: &[[f32; 3]], vel: &[[f32; 3]], cosmo: &Cosmo, params: &Params) -> Vec<LocalSub> {
    let n = pos.len();
    if n < params.n_min {
        return Vec::new();
    }
    let tree = KdTree::build(pos);
    let (rho, ngb) = densities(&tree, pos, params.k_dens, params.n_ngb);
    drop(tree);
    let mut cands = candidates(&rho, &ngb, params.n_ngb, params.n_min);
    drop(ngb);
    cands.sort_by(|a, b| a.len().cmp(&b.len()).then(a[0].cmp(&b[0])));
    // dependency levels of the laminar family
    let mut innermost = vec![NONE; n];
    let mut level = vec![0u32; cands.len()];
    for (ci, c) in cands.iter().enumerate() {
        let mut lv = 0;
        for &i in c {
            let j = innermost[i as usize];
            if j != NONE {
                lv = lv.max(level[j as usize] + 1);
            }
            innermost[i as usize] = ci as u32;
        }
        level[ci] = lv;
    }
    let max_level = level.iter().copied().max().unwrap_or(0);
    let mut claimed = vec![false; n];
    let mut subs: Vec<LocalSub> = Vec::new();
    for lv in 0..=max_level {
        let ids: Vec<usize> = (0..cands.len()).filter(|&c| level[c] == lv).collect();
        let res: Vec<Option<LocalSub>> = ids
            .par_iter()
            .with_max_len(1)
            .map(|&c| {
                let set: Vec<u32> = cands[c].iter().copied().filter(|&i| !claimed[i as usize]).collect();
                if set.len() < params.n_min { None } else { unbind(set, pos, vel, cosmo, params) }
            })
            .collect();
        for s in res.into_iter().flatten() {
            for &i in &s.members {
                claimed[i as usize] = true;
            }
            subs.push(s);
        }
    }
    subs.sort_by(|a, b| b.members.len().cmp(&a.members.len()).then(a.members[0].cmp(&b.members[0])));
    subs
}
