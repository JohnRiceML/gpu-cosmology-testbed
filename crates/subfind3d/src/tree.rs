//! Merger trees from most-bound tracer particles (the 2D subhalo-finder algorithm, by ID).
//!
//! **Descendants.** Each subhalo carries the IDs of its `n_tracers` most-bound particles,
//! weighted `1/(k+1)` by binding rank k. In the next snapshot each tracer votes for the
//! subhalo now holding it, or, if it is in a FoF group but in no subhalo, for that group's
//! central. The descendant is the candidate with the largest vote if it holds at least
//! `MIN_SCORE` of the total weight.
//!
//! **Skips.** A satellite whose tracers land in a central or nowhere is kept pending and the
//! snapshot after next is searched: a *satellite* receiving the vote there becomes the
//! descendant (one-snapshot skip); otherwise the provisional link to the central stands
//! (merger) or the branch ends (tracers lost).
//!
//! **Main progenitor**: the progenitor with the most bound particles (ties: lower id).
//! **Branches**: maximal main-progenitor chains, named by the global id of the last member.
//!
//! **Peak masses** along a branch (in particles), "pre-infall" = snapshots before the branch
//! is first a satellite (if it is a satellite already in its first snapshot, its first
//! snapshot is used and `born_satellite` is set):
//! * `mpeak_excl`      max exclusive bound mass over the whole branch (2D v4 convention)
//! * `mpeak_excl_pre`  max exclusive bound mass, pre-infall
//! * `mpeak_incl_pre`  max inclusive mass (group's central + satellites while central; own
//!   bound mass as satellite), pre-infall, and never below `mpeak_excl_pre`
//! * `mpeak_fof_pre`, `mpeak_m200c_pre`, `mpeak_m200m_pre`  max FoF / M200c / M200m of the
//!   group the branch is the central of, pre-infall

use crate::NONE;
use crate::output::StoredCatalog;
use std::collections::BTreeMap;
use std::io::{BufWriter, Write};
use std::path::Path;

pub const MIN_SCORE: f64 = 0.1;
pub const ID_STRIDE: u64 = 100_000_000;

pub fn global_id(snap: usize, idx: u32) -> u64 {
    snap as u64 * ID_STRIDE + idx as u64
}

/// Per-snapshot data kept for tree building (particle maps are dropped).
#[derive(Clone, Debug, Default)]
pub struct SnapSummary {
    pub a: f64,
    pub group: Vec<u32>,
    pub is_central: Vec<bool>,
    pub n_bound: Vec<u32>,
    pub vmax: Vec<f64>,
    pub pos: Vec<[f64; 3]>,
    pub tracers: Vec<Vec<u32>>,
    pub central_of_group: Vec<u32>,
    pub g_nfof: Vec<u32>,
    pub g_incl: Vec<u32>,
    pub g_m200c: Vec<u64>,
    pub g_m200m: Vec<u64>,
}

impl SnapSummary {
    pub fn from_stored(c: &StoredCatalog) -> SnapSummary {
        SnapSummary {
            a: c.a,
            group: c.group.clone(),
            is_central: c.is_central.clone(),
            n_bound: c.n_bound.clone(),
            vmax: c.vmax.clone(),
            pos: c.pos.clone(),
            tracers: c.tracers.clone(),
            central_of_group: c.g_central.clone(),
            g_nfof: c.g_nfof.clone(),
            g_incl: c.g_incl.clone(),
            g_m200c: c.g_m200c.clone(),
            g_m200m: c.g_m200m.clone(),
        }
    }
    pub fn len(&self) -> usize {
        self.group.len()
    }
    pub fn is_empty(&self) -> bool {
        self.group.is_empty()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkKind {
    Direct,
    Skip,
    IntoCentral,
}

impl LinkKind {
    pub fn name(self) -> &'static str {
        match self {
            LinkKind::Direct => "direct",
            LinkKind::Skip => "skip",
            LinkKind::IntoCentral => "into_central",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Desc {
    pub snap: usize,
    pub idx: u32,
    pub kind: LinkKind,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LinkStats {
    pub direct: u64,
    pub skip: u64,
    pub into_central: u64,
    pub lost: u64,
    pub last: u64,
}

type Vote = Option<(u32, bool, f64)>;

fn vote(tracers: &[u32], sub_of: &[u32], group_of: &[u32], next: &SnapSummary) -> Vote {
    let mut tally: Vec<(u32, f64)> = Vec::with_capacity(tracers.len());
    let mut total = 0.0;
    for (k, &t) in tracers.iter().enumerate() {
        let w = 1.0 / (k as f64 + 1.0);
        total += w;
        if t as usize >= sub_of.len() {
            continue;
        }
        let mut target = sub_of[t as usize];
        if target == NONE {
            let g = group_of[t as usize];
            if g != NONE {
                target = next.central_of_group[g as usize];
            }
        }
        if target == NONE {
            continue;
        }
        match tally.iter_mut().find(|e| e.0 == target) {
            Some(e) => e.1 += w,
            None => tally.push((target, w)),
        }
    }
    let best = tally.into_iter().max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))?;
    let frac = best.1 / total;
    (frac >= MIN_SCORE).then_some((best.0, next.is_central[best.0 as usize], frac))
}

#[derive(Default)]
pub struct Linker {
    pub snaps: Vec<SnapSummary>,
    pub desc: Vec<Vec<Option<Desc>>>,
    pending: Vec<(u32, Option<u32>)>,
    pending_snap: usize,
    pub stats: LinkStats,
}

impl Linker {
    pub fn new() -> Linker {
        Linker::default()
    }

    /// Add the next stored catalogue (increasing a). Its particle maps are used, not kept.
    pub fn add(&mut self, cat: &StoredCatalog) {
        let s = self.snaps.len();
        let summary = SnapSummary::from_stored(cat);
        self.desc.push(vec![None; summary.len()]);
        if s >= 2 && self.pending_snap == s - 2 {
            let pend = std::mem::take(&mut self.pending);
            for (i, fallback) in pend {
                let tr = &self.snaps[s - 2].tracers[i as usize];
                let d = match vote(tr, &cat.sub_of_id, &cat.group_of_id, &summary) {
                    Some((t, false, _)) => {
                        self.stats.skip += 1;
                        Some(Desc { snap: s, idx: t, kind: LinkKind::Skip })
                    }
                    _ => match fallback {
                        Some(t) => {
                            self.stats.into_central += 1;
                            Some(Desc { snap: s - 1, idx: t, kind: LinkKind::IntoCentral })
                        }
                        None => {
                            self.stats.lost += 1;
                            None
                        }
                    },
                };
                self.desc[s - 2][i as usize] = d;
            }
        }
        if s >= 1 {
            let prev = &self.snaps[s - 1];
            for i in 0..prev.len() {
                match vote(&prev.tracers[i], &cat.sub_of_id, &cat.group_of_id, &summary) {
                    Some((t, into_central, _)) if !(into_central && !prev.is_central[i]) => {
                        self.stats.direct += 1;
                        self.desc[s - 1][i] = Some(Desc { snap: s, idx: t, kind: LinkKind::Direct });
                    }
                    Some((t, _, _)) => self.pending.push((i as u32, Some(t))),
                    None => self.pending.push((i as u32, None)),
                }
            }
            self.pending_snap = s - 1;
        }
        self.snaps.push(summary);
    }

    pub fn finish(&mut self) {
        let s = self.pending_snap;
        for (i, fallback) in std::mem::take(&mut self.pending) {
            self.desc[s][i as usize] = match fallback {
                Some(t) => {
                    self.stats.into_central += 1;
                    Some(Desc { snap: s + 1, idx: t, kind: LinkKind::IntoCentral })
                }
                None => {
                    self.stats.lost += 1;
                    None
                }
            };
        }
        if let Some(last) = self.snaps.last() {
            self.stats.last = last.len() as u64;
        }
    }

    pub fn forest(&self) -> Forest {
        let ns = self.snaps.len();
        let mut mp: Vec<Vec<Option<(usize, u32)>>> = self.snaps.iter().map(|s| vec![None; s.len()]).collect();
        for s in 0..ns {
            for i in 0..self.snaps[s].len() {
                if let Some(d) = self.desc[s][i] {
                    let better = match mp[d.snap][d.idx as usize] {
                        None => true,
                        Some((ps, pi)) => {
                            let (a, b) = (self.snaps[s].n_bound[i], self.snaps[ps].n_bound[pi as usize]);
                            a > b || (a == b && global_id(s, i as u32) < global_id(ps, pi))
                        }
                    };
                    if better {
                        mp[d.snap][d.idx as usize] = Some((s, i as u32));
                    }
                }
            }
        }
        let is_mp = |s: usize, i: usize| self.desc[s][i].is_some_and(|d| mp[d.snap][d.idx as usize] == Some((s, i as u32)));
        let mut root: Vec<Vec<(usize, u32)>> = self.snaps.iter().map(|s| vec![(0, 0); s.len()]).collect();
        let mut bend = root.clone();
        for s in (0..ns).rev() {
            for i in 0..self.snaps[s].len() {
                let me = (s, i as u32);
                match self.desc[s][i] {
                    Some(d) => {
                        root[s][i] = root[d.snap][d.idx as usize];
                        bend[s][i] = if is_mp(s, i) { bend[d.snap][d.idx as usize] } else { me };
                    }
                    None => {
                        root[s][i] = me;
                        bend[s][i] = me;
                    }
                }
            }
        }
        let is_mp_all = (0..ns).map(|s| (0..self.snaps[s].len()).map(|i| is_mp(s, i)).collect()).collect();
        Forest { is_mp: is_mp_all, root, bend }
    }
}

pub struct Forest {
    pub is_mp: Vec<Vec<bool>>,
    pub root: Vec<Vec<(usize, u32)>>,
    pub bend: Vec<Vec<(usize, u32)>>,
}

#[derive(Clone, Debug, Default)]
pub struct Branch {
    pub end: (usize, u32),
    pub surviving: bool,
    pub host_at_last: Option<u32>,
    pub n_last: u32,
    pub vmax_last: f64,
    pub first_snap: usize,
    pub length: usize,
    pub infall_snap: Option<usize>,
    pub mpeak_excl: u32,
    pub a_peak_excl: f64,
    pub mpeak_excl_pre: u32,
    pub mpeak_incl_pre: u32,
    pub mpeak_fof_pre: u32,
    pub mpeak_m200c_pre: u64,
    pub mpeak_m200m_pre: u64,
    pub vpeak: f64,
    pub born_satellite: bool,
}

pub fn branches(linker: &Linker, forest: &Forest) -> Vec<Branch> {
    let ns = linker.snaps.len();
    // members of each branch in snapshot order
    let mut map: BTreeMap<(usize, u32), Vec<(usize, u32)>> = BTreeMap::new();
    for s in 0..ns {
        for i in 0..linker.snaps[s].len() {
            map.entry(forest.bend[s][i]).or_default().push((s, i as u32));
        }
    }
    let last = ns.saturating_sub(1);
    let mut out = Vec::with_capacity(map.len());
    for (end, mem) in map {
        let mut b = Branch { end, surviving: end.0 == last, first_snap: mem[0].0, length: mem.len(), ..Default::default() };
        b.infall_snap = mem.iter().find(|&&(s, i)| !linker.snaps[s].is_central[i as usize]).map(|&(s, _)| s);
        b.born_satellite = b.infall_snap == Some(mem[0].0);
        for &(s, i) in &mem {
            let sn = &linker.snaps[s];
            let i = i as usize;
            if sn.n_bound[i] > b.mpeak_excl {
                b.mpeak_excl = sn.n_bound[i];
                b.a_peak_excl = sn.a;
            }
            b.vpeak = b.vpeak.max(sn.vmax[i]);
            let pre = match b.infall_snap {
                None => true,
                Some(f) => s < f || (b.born_satellite && s == f),
            };
            if pre {
                b.mpeak_excl_pre = b.mpeak_excl_pre.max(sn.n_bound[i]);
                let g = sn.group[i] as usize;
                if sn.is_central[i] {
                    b.mpeak_incl_pre = b.mpeak_incl_pre.max(sn.g_incl[g]);
                    b.mpeak_fof_pre = b.mpeak_fof_pre.max(sn.g_nfof[g]);
                    b.mpeak_m200c_pre = b.mpeak_m200c_pre.max(sn.g_m200c[g]);
                    b.mpeak_m200m_pre = b.mpeak_m200m_pre.max(sn.g_m200m[g]);
                } else {
                    b.mpeak_incl_pre = b.mpeak_incl_pre.max(sn.n_bound[i]);
                }
            }
        }
        b.mpeak_incl_pre = b.mpeak_incl_pre.max(b.mpeak_excl_pre);
        let (es, ei) = end;
        let esn = &linker.snaps[es];
        b.n_last = esn.n_bound[ei as usize];
        b.vmax_last = esn.vmax[ei as usize];
        if b.surviving {
            b.host_at_last = Some(esn.group[ei as usize]);
        } else {
            let target = match linker.desc[es][ei as usize] {
                Some(d) => Some(forest.root[d.snap][d.idx as usize]),
                None => {
                    let c = esn.central_of_group[esn.group[ei as usize] as usize];
                    (c != NONE && c != ei).then(|| forest.root[es][c as usize])
                }
            };
            if let Some((rs, ri)) = target
                && rs == last
            {
                b.host_at_last = Some(linker.snaps[last].group[ri as usize]);
            }
        }
        out.push(b);
    }
    out
}

/// Write `tree.csv`, `branches.csv`, `branch_tracers.bin` and `snapshots.csv` into `out`.
pub fn write_trees(out: &Path, linker: &Linker, forest: &Forest, br: &[Branch], n_tracers: usize) -> std::io::Result<()> {
    let ns = linker.snaps.len();
    {
        let mut f = BufWriter::new(std::fs::File::create(out.join("snapshots.csv"))?);
        writeln!(f, "snap,a,n_subs")?;
        for (s, sn) in linker.snaps.iter().enumerate() {
            writeln!(f, "{s},{:.6},{}", sn.a, sn.len())?;
        }
    }
    {
        let mut f = BufWriter::new(std::fs::File::create(out.join("tree.csv"))?);
        writeln!(f, "subhalo_id,snap,sid,desc_id,kind,is_main_progenitor,branch_id,tree_root_id")?;
        for s in 0..ns {
            for i in 0..linker.snaps[s].len() {
                let (d, k) = match linker.desc[s][i] {
                    Some(d) => (global_id(d.snap, d.idx) as i64, d.kind.name()),
                    None => (-1, "none"),
                };
                let be = forest.bend[s][i];
                let ro = forest.root[s][i];
                writeln!(
                    f,
                    "{},{s},{i},{d},{k},{},{},{}",
                    global_id(s, i as u32),
                    forest.is_mp[s][i] as u8,
                    global_id(be.0, be.1),
                    global_id(ro.0, ro.1)
                )?;
            }
        }
    }
    {
        let mut f = BufWriter::new(std::fs::File::create(out.join("branches.csv"))?);
        writeln!(
            f,
            "branch_id,status,end_snap,end_sid,host_gid_at_last,first_a,last_a,length,a_infall,born_satellite,n_last,vmax_last,\
             mpeak_excl,a_peak_excl,mpeak_excl_pre,mpeak_incl_pre,mpeak_fof_pre,mpeak_m200c_pre,mpeak_m200m_pre,vpeak,x,y,z"
        )?;
        for b in br {
            let (es, ei) = b.end;
            let p = linker.snaps[es].pos[ei as usize];
            writeln!(
                f,
                "{},{},{es},{ei},{},{:.6},{:.6},{},{},{},{},{:.4},{},{:.6},{},{},{},{},{},{:.4},{:.6},{:.6},{:.6}",
                global_id(es, ei),
                if b.surviving { "surviving" } else { "disrupted" },
                b.host_at_last.map_or(-1, |h| h as i64),
                linker.snaps[b.first_snap].a,
                linker.snaps[es].a,
                b.length,
                b.infall_snap.map_or(-1.0, |s| linker.snaps[s].a),
                b.born_satellite as u8,
                b.n_last,
                b.vmax_last,
                b.mpeak_excl,
                b.a_peak_excl,
                b.mpeak_excl_pre,
                b.mpeak_incl_pre,
                b.mpeak_fof_pre,
                b.mpeak_m200c_pre,
                b.mpeak_m200m_pre,
                b.vpeak,
                p[0],
                p[1],
                p[2]
            )?;
        }
    }
    {
        let mut v = Vec::with_capacity(16 + br.len() * (8 + 4 * n_tracers));
        v.extend_from_slice(b"S3DBTRC1");
        v.extend_from_slice(&(br.len() as u32).to_le_bytes());
        v.extend_from_slice(&(n_tracers as u32).to_le_bytes());
        for b in br {
            v.extend_from_slice(&global_id(b.end.0, b.end.1).to_le_bytes());
            let tr = &linker.snaps[b.end.0].tracers[b.end.1 as usize];
            for k in 0..n_tracers {
                v.extend_from_slice(&tr.get(k).copied().unwrap_or(NONE).to_le_bytes());
            }
        }
        std::fs::write(out.join("branch_tracers.bin"), v)?;
    }
    Ok(())
}

/// Build the trees of a finished run from its stored catalogues.
pub fn build_trees(out: &Path, n_tracers: usize) -> Result<serde_json::Value, String> {
    let t0 = std::time::Instant::now();
    let cats = crate::output::list_catalogs(out);
    if cats.is_empty() {
        return Err(format!("{}: no catalogues", out.display()));
    }
    let mut linker = Linker::new();
    for (i, (_, t)) in cats.iter().enumerate() {
        let c = crate::output::read_catalog(out, t)?;
        // a sparse link map must cover exactly the tracers the linker will look up in it
        if let Some(cov) = &c.map_covers {
            let want: Vec<String> = cats[..i].iter().rev().take(2).map(|(_, x)| x.clone()).collect();
            if *cov != want {
                return Err(format!("maps_{t}.bin is a link map covering {cov:?}, but the previous catalogues are {want:?}"));
            }
        }
        linker.add(&c);
    }
    linker.finish();
    let forest = linker.forest();
    let br = branches(&linker, &forest);
    write_trees(out, &linker, &forest, &br, n_tracers).map_err(|e| e.to_string())?;
    let st = linker.stats;
    Ok(serde_json::json!({
        "n_snapshots": cats.len(), "n_branches": br.len(),
        "n_surviving": br.iter().filter(|b| b.surviving).count(),
        "links": {"direct": st.direct, "skip": st.skip, "into_central": st.into_central, "lost": st.lost, "last": st.last},
        "seconds": t0.elapsed().as_secs_f64(),
    }))
}
