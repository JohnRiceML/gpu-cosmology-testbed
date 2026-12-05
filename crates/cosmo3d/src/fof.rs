//! Quick periodic friends-of-friends (validation only; the science finder is crates/subfind3d).
//! Cell grid of side >= linking length, union-find with path halving.

fn find(p: &mut [u32], mut i: u32) -> u32 {
    while p[i as usize] != i {
        let g = p[p[i as usize] as usize];
        p[i as usize] = g;
        i = g;
    }
    i
}

/// Group sizes (descending) for linking length `b` (Mpc/h).
pub fn fof_sizes(pos: &[[f32; 3]], box_l: f64, b: f64) -> Vec<usize> {
    let n = pos.len();
    let nc = ((box_l / b).floor() as usize).clamp(3, 512);
    let cs = box_l / nc as f64;
    let cell_of = |x: &[f32; 3]| -> [usize; 3] { [((x[0] as f64 / cs) as usize).min(nc - 1), ((x[1] as f64 / cs) as usize).min(nc - 1), ((x[2] as f64 / cs) as usize).min(nc - 1)] };
    let mut head = vec![u32::MAX; nc * nc * nc];
    let mut next = vec![u32::MAX; n];
    for (i, x) in pos.iter().enumerate() {
        let c = cell_of(x);
        let ci = c[0] + nc * (c[1] + nc * c[2]);
        next[i] = head[ci];
        head[ci] = i as u32;
    }
    let mut parent: Vec<u32> = (0..n as u32).collect();
    let b2 = b * b;
    let l = box_l;
    for i in 0..n {
        let xi = pos[i];
        let c = cell_of(&xi);
        for dz in 0..3 {
            for dy in 0..3 {
                for dx in 0..3 {
                    let cx = (c[0] + nc + dx - 1) % nc;
                    let cy = (c[1] + nc + dy - 1) % nc;
                    let cz = (c[2] + nc + dz - 1) % nc;
                    let mut j = head[cx + nc * (cy + nc * cz)];
                    while j != u32::MAX {
                        if (j as usize) > i {
                            let xj = pos[j as usize];
                            let mut r2 = 0.0;
                            for k in 0..3 {
                                let mut d = xj[k] as f64 - xi[k] as f64;
                                d -= l * (d / l).round();
                                r2 += d * d;
                            }
                            if r2 < b2 {
                                let ri = find(&mut parent, i as u32);
                                let rj = find(&mut parent, j);
                                if ri != rj {
                                    let (lo, hi) = if ri < rj { (ri, rj) } else { (rj, ri) };
                                    parent[hi as usize] = lo;
                                }
                            }
                        }
                        j = next[j as usize];
                    }
                }
            }
        }
    }
    let mut count = vec![0usize; n];
    for i in 0..n {
        let r = find(&mut parent, i as u32);
        count[r as usize] += 1;
    }
    let mut sizes: Vec<usize> = count.into_iter().filter(|&c| c > 1).collect();
    sizes.sort_unstable_by(|a, b| b.cmp(a));
    sizes
}
