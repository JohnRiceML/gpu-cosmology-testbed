//! Static 3D kd-tree: k-nearest-neighbour queries (SPH densities, SUBFIND neighbour graph)
//! and Barnes-Hut evaluation of the Plummer-softened 1/r potential (unbinding).
//!
//! Built by median splits along the longest side of each node's bounding box (leaves of at
//! most `LEAF` points). Every node stores its tight bounding box, point count and centre of
//! mass (equal masses). Queries are read-only and run in parallel.
//!
//! **Barnes-Hut opening criterion** (geometric): a node of longest side `s` is used as a
//! monopole for a target at distance `d` from its centre of mass if `s < theta * d` and the
//! target lies outside the node's bounding box; otherwise it is opened. Leaves are summed
//! directly. The default `theta = 0.5` (see `Params`) gives potential errors of ~1e-3.

use rayon::prelude::*;

const LEAF: usize = 8;
const NONE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
struct Node {
    lo: u32,
    hi: u32,
    bmin: [f32; 3],
    bmax: [f32; 3],
    left: u32,
    right: u32,
    com: [f64; 3],
    size: f64,
}

pub struct KdTree {
    /// `idx[k]` = original index of the k-th point in tree order.
    idx: Vec<u32>,
    pts: Vec<[f32; 3]>,
    nodes: Vec<Node>,
}

#[inline]
fn bbox_dist2(q: [f32; 3], bmin: [f32; 3], bmax: [f32; 3]) -> f32 {
    let mut s = 0.0;
    for k in 0..3 {
        let d = (bmin[k] - q[k]).max(q[k] - bmax[k]).max(0.0);
        s += d * d;
    }
    s
}

#[inline]
pub fn dist2(a: [f32; 3], b: [f32; 3]) -> f32 {
    let (x, y, z) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    x * x + y * y + z * z
}

impl KdTree {
    pub fn build(points: &[[f32; 3]]) -> KdTree {
        let n = points.len();
        assert!(n < NONE as usize);
        let mut t = KdTree { idx: (0..n as u32).collect(), pts: Vec::new(), nodes: Vec::with_capacity(2 * n / LEAF + 2) };
        if n > 0 {
            t.build_rec(points, 0, n);
        }
        t.pts = t.idx.iter().map(|&i| points[i as usize]).collect();
        t
    }

    pub fn len(&self) -> usize {
        self.idx.len()
    }

    pub fn is_empty(&self) -> bool {
        self.idx.is_empty()
    }

    fn build_rec(&mut self, points: &[[f32; 3]], lo: usize, hi: usize) -> u32 {
        let mut bmin = [f32::INFINITY; 3];
        let mut bmax = [f32::NEG_INFINITY; 3];
        let mut s = [0.0f64; 3];
        for &i in &self.idx[lo..hi] {
            let p = points[i as usize];
            for k in 0..3 {
                bmin[k] = bmin[k].min(p[k]);
                bmax[k] = bmax[k].max(p[k]);
                s[k] += p[k] as f64;
            }
        }
        let cnt = (hi - lo) as f64;
        let ext = [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]];
        let id = self.nodes.len() as u32;
        self.nodes.push(Node {
            lo: lo as u32,
            hi: hi as u32,
            bmin,
            bmax,
            left: NONE,
            right: NONE,
            com: [s[0] / cnt, s[1] / cnt, s[2] / cnt],
            size: ext[0].max(ext[1]).max(ext[2]) as f64,
        });
        if hi - lo > LEAF && (ext[0] > 0.0 || ext[1] > 0.0 || ext[2] > 0.0) {
            let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
                0
            } else if ext[1] >= ext[2] {
                1
            } else {
                2
            };
            let mid = (lo + hi) / 2;
            self.idx[lo..hi].select_nth_unstable_by(mid - lo, |&a, &b| {
                points[a as usize][axis].total_cmp(&points[b as usize][axis]).then(a.cmp(&b))
            });
            let l = self.build_rec(points, lo, mid);
            let r = self.build_rec(points, mid, hi);
            self.nodes[id as usize].left = l;
            self.nodes[id as usize].right = r;
        }
        id
    }

    /// The `k` nearest points to `q` (including a point at q itself), as (squared distance,
    /// original index), sorted by increasing distance (ties by index).
    pub fn knn(&self, q: [f32; 3], k: usize, out: &mut Vec<(f32, u32)>, stack: &mut Vec<u32>) {
        out.clear();
        stack.clear();
        if self.nodes.is_empty() || k == 0 {
            return;
        }
        stack.push(0);
        while let Some(ni) = stack.pop() {
            let nd = &self.nodes[ni as usize];
            if out.len() == k && bbox_dist2(q, nd.bmin, nd.bmax) > out[k - 1].0 {
                continue;
            }
            if nd.left == NONE {
                for t in nd.lo..nd.hi {
                    let d2 = dist2(q, self.pts[t as usize]);
                    let oi = self.idx[t as usize];
                    if out.len() < k || (d2, oi) < (out[k - 1].0, out[k - 1].1) {
                        let pos = out.partition_point(|e| (e.0, e.1) < (d2, oi));
                        if out.len() == k {
                            out.pop();
                        }
                        out.insert(pos, (d2, oi));
                    }
                }
            } else {
                let (l, r) = (nd.left, nd.right);
                let dl = bbox_dist2(q, self.nodes[l as usize].bmin, self.nodes[l as usize].bmax);
                let dr = bbox_dist2(q, self.nodes[r as usize].bmin, self.nodes[r as usize].bmax);
                // push the farther first so the nearer is processed first
                if dl <= dr {
                    stack.push(r);
                    stack.push(l);
                } else {
                    stack.push(l);
                    stack.push(r);
                }
            }
        }
    }

    /// For every point (original order): S_i = sum_{j != i} 1 / sqrt(|x_i - x_j|^2 + eps2),
    /// with Barnes-Hut monopoles for nodes passing the opening criterion.
    pub fn inv_dist_sum(&self, eps2: f64, theta: f64) -> Vec<f64> {
        let n = self.pts.len();
        let mut tree_order = vec![0.0f64; n];
        let th2 = theta * theta;
        tree_order.par_iter_mut().enumerate().with_min_len(32).for_each_init(Vec::new, |stack: &mut Vec<u32>, (t, out)| {
            let q = self.pts[t];
            let qd = [q[0] as f64, q[1] as f64, q[2] as f64];
            let mut s = 0.0f64;
            stack.clear();
            stack.push(0);
            while let Some(ni) = stack.pop() {
                let nd = &self.nodes[ni as usize];
                if nd.left == NONE {
                    for u in nd.lo..nd.hi {
                        if u as usize == t {
                            continue;
                        }
                        let p = self.pts[u as usize];
                        let d2 = (p[0] as f64 - qd[0]).powi(2) + (p[1] as f64 - qd[1]).powi(2) + (p[2] as f64 - qd[2]).powi(2);
                        s += 1.0 / (d2 + eps2).sqrt();
                    }
                    continue;
                }
                let d2 = (nd.com[0] - qd[0]).powi(2) + (nd.com[1] - qd[1]).powi(2) + (nd.com[2] - qd[2]).powi(2);
                let inside = bbox_dist2(q, nd.bmin, nd.bmax) == 0.0;
                if !inside && nd.size * nd.size < th2 * d2 {
                    s += (nd.hi - nd.lo) as f64 / (d2 + eps2).sqrt();
                } else {
                    stack.push(nd.left);
                    stack.push(nd.right);
                }
            }
            *out = s;
        });
        let mut res = vec![0.0f64; n];
        for (t, &i) in self.idx.iter().enumerate() {
            res[i as usize] = tree_order[t];
        }
        res
    }

    /// Original indices of the points within `r` of `q`.
    pub fn within(&self, q: [f32; 3], r: f32, out: &mut Vec<u32>) {
        out.clear();
        if self.nodes.is_empty() {
            return;
        }
        let r2 = r * r;
        let mut stack = vec![0u32];
        while let Some(ni) = stack.pop() {
            let nd = &self.nodes[ni as usize];
            if bbox_dist2(q, nd.bmin, nd.bmax) > r2 {
                continue;
            }
            if nd.left == NONE {
                for t in nd.lo..nd.hi {
                    if dist2(q, self.pts[t as usize]) <= r2 {
                        out.push(self.idx[t as usize]);
                    }
                }
            } else {
                stack.push(nd.left);
                stack.push(nd.right);
            }
        }
    }
}

/// Exact S_i = sum_{j != i} 1/sqrt(r_ij^2 + eps2) by direct summation (parallel over i).
pub fn inv_dist_sum_direct(p: &[[f32; 3]], eps2: f64) -> Vec<f64> {
    let n = p.len();
    let f = |i: usize| {
        let q = p[i];
        let mut s = 0.0f64;
        for (j, r) in p.iter().enumerate() {
            if j != i {
                let d2 = (r[0] as f64 - q[0] as f64).powi(2) + (r[1] as f64 - q[1] as f64).powi(2) + (r[2] as f64 - q[2] as f64).powi(2);
                s += 1.0 / (d2 + eps2).sqrt();
            }
        }
        s
    };
    if n >= 512 { (0..n).into_par_iter().with_min_len(16).map(f).collect() } else { (0..n).map(f).collect() }
}
