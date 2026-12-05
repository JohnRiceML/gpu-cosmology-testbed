//! Periodic 3D friends-of-friends.
//!
//! Particles are binned in a cubic cell grid of side >= the linking length `l` (so all
//! friends of a particle lie in its 27 neighbouring cells), sorted by cell key. Occupied cells
//! are processed in parallel; each unordered pair of particles closer than `l` (minimum image)
//! is united in a lock-free union-find (`AtomicU32` parents, linking the larger root under the
//! smaller, path halving), which yields the unique connected components regardless of thread
//! timing. Groups with at least `n_min` members are returned, members sorted by particle
//! index, groups sorted by size (descending), ties by smallest member.

use rayon::prelude::*;
use std::sync::atomic::{AtomicU32, Ordering};

pub struct Groups {
    /// Particle indices (into the snapshot arrays), group by group.
    pub members: Vec<u32>,
    pub offsets: Vec<usize>,
}

impl Groups {
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn group(&self, g: usize) -> &[u32] {
        &self.members[self.offsets[g]..self.offsets[g + 1]]
    }
}

fn find(par: &[AtomicU32], mut x: u32) -> u32 {
    loop {
        let p = par[x as usize].load(Ordering::Acquire);
        if p == x {
            return x;
        }
        let gp = par[p as usize].load(Ordering::Acquire);
        if gp != p {
            let _ = par[x as usize].compare_exchange_weak(p, gp, Ordering::AcqRel, Ordering::Relaxed);
        }
        x = p;
    }
}

fn union(par: &[AtomicU32], a: u32, b: u32) {
    loop {
        let ra = find(par, a);
        let rb = find(par, b);
        if ra == rb {
            return;
        }
        let (hi, lo) = if ra > rb { (ra, rb) } else { (rb, ra) };
        if par[hi as usize].compare_exchange(hi, lo, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            return;
        }
    }
}

/// Friends-of-friends with linking length `link` in a periodic box of side `l`.
pub fn fof(pos: &[[f32; 3]], l: f64, link: f64, n_min: usize) -> Groups {
    let n = pos.len();
    assert!(n < u32::MAX as usize);
    let nc = ((l / link).floor() as i64).clamp(1, 1600);
    let cs = l / nc as f64;
    let cell = |p: [f32; 3]| -> [i64; 3] {
        let mut c = [0i64; 3];
        for k in 0..3 {
            c[k] = ((p[k] as f64 / cs) as i64).clamp(0, nc - 1);
        }
        c
    };
    let key = |c: [i64; 3]| -> u64 { ((c[2] * nc + c[1]) * nc + c[0]) as u64 };
    let mut order: Vec<(u64, u32)> = pos.par_iter().enumerate().map(|(i, &p)| (key(cell(p)), i as u32)).collect();
    order.par_sort_unstable();
    let sp: Vec<[f32; 3]> = order.par_iter().map(|&(_, i)| pos[i as usize]).collect();
    // occupied cells: (key, start, end) in sorted order
    let mut cells: Vec<(u64, u32, u32)> = Vec::new();
    {
        let mut s = 0usize;
        while s < n {
            let k = order[s].0;
            let mut e = s + 1;
            while e < n && order[e].0 == k {
                e += 1;
            }
            cells.push((k, s as u32, e as u32));
            s = e;
        }
    }
    let ukeys: Vec<u64> = cells.iter().map(|c| c.0).collect();
    let par: Vec<AtomicU32> = (0..n as u32).map(AtomicU32::new).collect();
    let link2 = (link * link) as f32;
    let lf = l as f32;
    let half = 0.5 * lf;
    let mi = |d: f32| -> f32 {
        if d > half {
            d - lf
        } else if d < -half {
            d + lf
        } else {
            d
        }
    };
    cells.par_iter().with_min_len(64).for_each(|&(k, s, e)| {
        let kk = k as i64;
        let c = [kk % nc, (kk / nc) % nc, kk / (nc * nc)];
        let mut nks: Vec<u64> = Vec::with_capacity(27);
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let q = [(c[0] + dx).rem_euclid(nc), (c[1] + dy).rem_euclid(nc), (c[2] + dz).rem_euclid(nc)];
                    let nk = key(q);
                    if nk >= k {
                        nks.push(nk);
                    }
                }
            }
        }
        nks.sort_unstable();
        nks.dedup();
        for &nk in &nks {
            let (s2, e2) = if nk == k {
                (s, e)
            } else {
                match ukeys.binary_search(&nk) {
                    Ok(ci) => (cells[ci].1, cells[ci].2),
                    Err(_) => continue,
                }
            };
            for i in s..e {
                let pi = sp[i as usize];
                let j0 = if nk == k { i + 1 } else { s2 };
                for j in j0..e2 {
                    let pj = sp[j as usize];
                    let (dx, dy, dz) = (mi(pj[0] - pi[0]), mi(pj[1] - pi[1]), mi(pj[2] - pi[2]));
                    if dx * dx + dy * dy + dz * dz <= link2 {
                        union(&par, i, j);
                    }
                }
            }
        }
    });
    // roots (in sorted index space)
    let root: Vec<u32> = (0..n as u32).into_par_iter().map(|i| find(&par, i)).collect();
    let mut size = vec![0u32; n];
    for &r in &root {
        size[r as usize] += 1;
    }
    let mut glist: Vec<(u32, u32)> = Vec::new(); // (sorted-index root, original member) pairs of big groups
    for (i, &r) in root.iter().enumerate() {
        if size[r as usize] as usize >= n_min {
            glist.push((r, order[i].1));
        }
    }
    glist.par_sort_unstable();
    // split by root, sort members, then order the groups
    let mut groups: Vec<Vec<u32>> = Vec::new();
    let mut s = 0;
    while s < glist.len() {
        let r = glist[s].0;
        let mut e = s;
        while e < glist.len() && glist[e].0 == r {
            e += 1;
        }
        let mut m: Vec<u32> = glist[s..e].iter().map(|x| x.1).collect();
        m.sort_unstable();
        groups.push(m);
        s = e;
    }
    groups.par_sort_by(|a, b| b.len().cmp(&a.len()).then(a[0].cmp(&b[0])));
    let mut offsets = Vec::with_capacity(groups.len() + 1);
    let mut members = Vec::with_capacity(glist.len());
    offsets.push(0);
    for g in groups {
        members.extend_from_slice(&g);
        offsets.push(members.len());
    }
    Groups { members, offsets }
}

/// O(n^2) reference implementation (tests only).
pub fn fof_brute(pos: &[[f32; 3]], l: f64, link: f64, n_min: usize) -> Vec<Vec<u32>> {
    let n = pos.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn f(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let half = 0.5 * l;
    for i in 0..n {
        for j in i + 1..n {
            let mut d2 = 0.0;
            for k in 0..3 {
                let mut d = pos[j][k] as f64 - pos[i][k] as f64;
                if d > half {
                    d -= l;
                } else if d < -half {
                    d += l;
                }
                d2 += d * d;
            }
            if d2 <= link * link {
                let (a, b) = (f(&mut parent, i), f(&mut parent, j));
                if a != b {
                    parent[a.max(b)] = a.min(b);
                }
            }
        }
    }
    let mut map: std::collections::BTreeMap<usize, Vec<u32>> = Default::default();
    for i in 0..n {
        let r = f(&mut parent, i);
        map.entry(r).or_default().push(i as u32);
    }
    let mut g: Vec<Vec<u32>> = map.into_values().filter(|v| v.len() >= n_min).collect();
    g.sort_by(|a, b| b.len().cmp(&a.len()).then(a[0].cmp(&b[0])));
    g
}
