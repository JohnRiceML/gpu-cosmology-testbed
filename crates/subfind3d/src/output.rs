//! Catalogue files (one set per snapshot, in `<out>/catalogs/`), masses in particles:
//!
//! * `groups_a{a:.4}.csv` — gid, n_fof, central_sid (-1 none), n_sub, m_excl_central, m_incl,
//!   m200c, r200c, m200m, r200m, x, y, z (radii and centre comoving Mpc/h)
//! * `subs_a{a:.4}.csv` — sid, gid, is_central, n_bound, x, y, z, vx, vy, vz, vmax, rmax,
//!   r_half, most_bound_id
//! * `tracers_a{a:.4}.bin` — `S3DTRAC1`, u32 n_sub, u32 n_tr, then n_sub*n_tr u32 IDs (most
//!   bound first, padded with 0xFFFFFFFF)
//! * `maps_a{a:.4}.bin` — `S3DMAPS1`, u64 N, then u32 sub_of_id[N], u32 group_of_id[N]
//!   (indexed by particle ID; 0xFFFFFFFF = none). Dense; written for the final snapshot (a = 1,
//!   used by the CDM-WDM matching) or when lean maps are off.
//!   Lean (v5) intermediate snapshots instead get a sparse *link map* `S3DMAPS2`: u64 N,
//!   u32 n_cover, n_cover x (u32 len, tag bytes) naming the catalogues whose tracers it covers
//!   (the two previous ones, which are all the tree linker ever looks up in it), u64 n_entries,
//!   then n_entries x (u32 id, u32 sub, u32 group) sorted by id; absent IDs mean none/none.
//!   Link maps are deleted once the trees are built.
//! * `cat_a{a:.4}.json` — header, counts, timings; written last (marks the catalogue complete).

use crate::{Catalog, NONE, Params};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

pub fn tag(a: f64) -> String {
    format!("a{a:.4}")
}

pub fn cat_dir(out: &Path) -> PathBuf {
    out.join("catalogs")
}

fn i64_or_none(x: u32) -> i64 {
    if x == NONE { -1 } else { x as i64 }
}

/// How to store the particle-ID maps of a catalogue.
#[derive(Clone, Debug)]
pub enum MapMode {
    /// full `S3DMAPS1` arrays
    Dense,
    /// `S3DMAPS2` link map restricted to `ids` (sorted, unique): the tracers of the catalogues
    /// `covers` (tags), i.e. everything the tree linker will look up in this snapshot.
    Sparse { ids: Vec<u32>, covers: Vec<String> },
}

/// Tracer IDs (all subhaloes) of a stored catalogue, without reading its csv or maps.
pub fn read_tracer_ids(out: &Path, t: &str) -> Result<Vec<u32>, String> {
    let b = std::fs::read(cat_dir(out).join(format!("tracers_{t}.bin"))).map_err(|e| format!("tracers_{t}: {e}"))?;
    if b.len() < 16 || &b[0..8] != b"S3DTRAC1" {
        return Err(format!("tracers_{t}.bin: bad magic"));
    }
    let ns = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
    let ntr = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
    Ok(read_u32s(&b[16..16 + 4 * ns * ntr]).into_iter().filter(|&x| x != NONE).collect())
}

/// Map mode for a new catalogue at `a` in `out` when lean maps are on: dense for the final
/// snapshot (a >= final_a), otherwise a link map covering the tracers of the (up to) two
/// previous stored catalogues. Falls back to dense if a later catalogue already exists (out of
/// order processing), so that no link map can ever miss a lookup.
pub fn lean_map_mode(out: &Path, a: f64, final_a: f64) -> MapMode {
    if a >= final_a {
        return MapMode::Dense;
    }
    let t = tag(a);
    let cats: Vec<(f64, String)> = list_catalogs(out).into_iter().filter(|(_, x)| *x != t).collect();
    if cats.iter().any(|(b, _)| *b > a) {
        return MapMode::Dense;
    }
    let prev: Vec<String> = cats.iter().rev().take(2).map(|(_, x)| x.clone()).collect();
    let mut ids = Vec::new();
    for p in &prev {
        match read_tracer_ids(out, p) {
            Ok(v) => ids.extend(v),
            Err(_) => return MapMode::Dense,
        }
    }
    ids.sort_unstable();
    ids.dedup();
    MapMode::Sparse { ids, covers: prev }
}

pub fn write_catalog(out: &Path, cat: &Catalog, params: &Params, extra: serde_json::Value) -> std::io::Result<()> {
    write_catalog_maps(out, cat, params, extra, &MapMode::Dense)
}

pub fn write_catalog_maps(out: &Path, cat: &Catalog, params: &Params, extra: serde_json::Value, maps: &MapMode) -> std::io::Result<()> {
    let d = cat_dir(out);
    std::fs::create_dir_all(&d)?;
    let t = tag(cat.header.a);
    {
        let mut f = BufWriter::new(std::fs::File::create(d.join(format!("groups_{t}.csv")))?);
        writeln!(f, "gid,n_fof,central_sid,n_sub,m_excl_central,m_incl,m200c,r200c,m200m,r200m,x,y,z")?;
        for (g, r) in cat.groups.iter().enumerate() {
            writeln!(
                f,
                "{g},{},{},{},{},{},{},{:.6},{},{:.6},{:.6},{:.6},{:.6}",
                r.n_fof,
                i64_or_none(r.central),
                r.n_sub,
                r.m_excl_central,
                r.m_incl,
                r.m200c,
                r.r200c,
                r.m200m,
                r.r200m,
                r.pos[0],
                r.pos[1],
                r.pos[2]
            )?;
        }
    }
    {
        let mut f = BufWriter::new(std::fs::File::create(d.join(format!("subs_{t}.csv")))?);
        writeln!(f, "sid,gid,is_central,n_bound,x,y,z,vx,vy,vz,vmax,rmax,r_half,most_bound_id")?;
        for (s, r) in cat.subs.iter().enumerate() {
            writeln!(
                f,
                "{s},{},{},{},{:.6},{:.6},{:.6},{:.3},{:.3},{:.3},{:.4},{:.6},{:.6},{}",
                r.group,
                r.is_central as u8,
                r.n_bound,
                r.pos[0],
                r.pos[1],
                r.pos[2],
                r.vel[0],
                r.vel[1],
                r.vel[2],
                r.vmax,
                r.rmax,
                r.r_half,
                r.most_bound_id
            )?;
        }
    }
    {
        let ntr = params.n_tracers;
        let mut b = Vec::with_capacity(16 + 4 * ntr * cat.subs.len());
        b.extend_from_slice(b"S3DTRAC1");
        b.extend_from_slice(&(cat.subs.len() as u32).to_le_bytes());
        b.extend_from_slice(&(ntr as u32).to_le_bytes());
        for s in &cat.subs {
            for k in 0..ntr {
                b.extend_from_slice(&s.tracers.get(k).copied().unwrap_or(NONE).to_le_bytes());
            }
        }
        std::fs::write(d.join(format!("tracers_{t}.bin")), b)?;
    }
    match maps {
        MapMode::Dense => {
            let n = cat.sub_of_id.len();
            let mut b = Vec::with_capacity(16 + 8 * n);
            b.extend_from_slice(b"S3DMAPS1");
            b.extend_from_slice(&(n as u64).to_le_bytes());
            for arr in [&cat.sub_of_id, &cat.group_of_id] {
                for &x in arr.iter() {
                    b.extend_from_slice(&x.to_le_bytes());
                }
            }
            std::fs::write(d.join(format!("maps_{t}.bin")), b)?;
        }
        MapMode::Sparse { ids, covers } => {
            let n = cat.sub_of_id.len();
            let mut b = Vec::new();
            b.extend_from_slice(b"S3DMAPS2");
            b.extend_from_slice(&(n as u64).to_le_bytes());
            b.extend_from_slice(&(covers.len() as u32).to_le_bytes());
            for c in covers {
                b.extend_from_slice(&(c.len() as u32).to_le_bytes());
                b.extend_from_slice(c.as_bytes());
            }
            let ent: Vec<(u32, u32, u32)> = ids
                .iter()
                .filter(|&&id| (id as usize) < n)
                .map(|&id| (id, cat.sub_of_id[id as usize], cat.group_of_id[id as usize]))
                .filter(|e| e.1 != NONE || e.2 != NONE)
                .collect();
            b.extend_from_slice(&(ent.len() as u64).to_le_bytes());
            for (id, s, g) in ent {
                for x in [id, s, g] {
                    b.extend_from_slice(&x.to_le_bytes());
                }
            }
            std::fs::write(d.join(format!("maps_{t}.bin")), b)?;
        }
    }
    let h = &cat.header;
    let tm = &cat.timings;
    let meta = serde_json::json!({
        "a": h.a, "n_side": h.n_side, "N": h.n, "box": h.box_size, "omega_m": h.omega_m, "omega_l": h.omega_l,
        "h": h.h, "particle_mass": h.particle_mass, "softening": h.softening, "seed": h.seed, "M_hm_particles": h.m_hm,
        "step": h.step, "n_groups": cat.groups.len(), "n_subs": cat.subs.len(), "n_grouped": cat.n_grouped,
        "n_bound": cat.subs.iter().map(|s| s.n_bound as u64).sum::<u64>(),
        "timings_s": {"read": tm.read_s, "fof": tm.fof_s, "grid": tm.grid_s, "subfind_so": tm.subfind_s,
                      "assemble": tm.assemble_s, "write": tm.write_s, "wall": tm.wall_s, "cpu": tm.cpu_s},
        "params": {"link_b": params.link_b, "n_min": params.n_min, "k_dens": params.k_dens, "n_ngb": params.n_ngb,
                   "theta": params.theta, "direct_max": params.direct_max, "max_unbind_frac": params.max_unbind_frac,
                   "n_tracers": params.n_tracers, "hubble_flow": params.hubble_flow},
        "extra": extra,
    });
    std::fs::write(d.join(format!("cat_{t}.json")), serde_json::to_string_pretty(&meta).unwrap())?;
    Ok(())
}

/// What the tree builder needs from one stored catalogue.
#[derive(Clone, Debug, Default)]
pub struct StoredCatalog {
    pub a: f64,
    pub n_side: u32,
    pub box_size: f64,
    // subs
    pub group: Vec<u32>,
    pub is_central: Vec<bool>,
    pub n_bound: Vec<u32>,
    pub pos: Vec<[f64; 3]>,
    pub vel: Vec<[f64; 3]>,
    pub vmax: Vec<f64>,
    pub tracers: Vec<Vec<u32>>,
    // groups
    pub g_nfof: Vec<u32>,
    pub g_central: Vec<u32>,
    pub g_incl: Vec<u32>,
    pub g_m200c: Vec<u64>,
    pub g_m200m: Vec<u64>,
    // maps (by particle ID)
    pub sub_of_id: Vec<u32>,
    pub group_of_id: Vec<u32>,
    /// Some(tags) when the maps came from a sparse link map covering those catalogues' tracers
    pub map_covers: Option<Vec<String>>,
}

fn read_csv(path: &Path) -> Result<(Vec<String>, Vec<Vec<String>>), String> {
    let s = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut lines = s.lines();
    let h: Vec<String> = lines.next().unwrap_or("").split(',').map(|x| x.trim().to_string()).collect();
    let rows = lines.filter(|l| !l.trim().is_empty()).map(|l| l.split(',').map(|x| x.trim().to_string()).collect()).collect();
    Ok((h, rows))
}

fn col(h: &[String], name: &str) -> Result<usize, String> {
    h.iter().position(|x| x == name).ok_or_else(|| format!("missing column {name}"))
}

fn read_u32s(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// List stored catalogues (complete ones: with cat_*.json), sorted by a.
pub fn list_catalogs(out: &Path) -> Vec<(f64, String)> {
    let mut v = Vec::new();
    if let Ok(rd) = std::fs::read_dir(cat_dir(out)) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if let Some(t) = name.strip_prefix("cat_a").and_then(|r| r.strip_suffix(".json"))
                && let Ok(a) = t.parse::<f64>()
            {
                v.push((a, format!("a{t}")));
            }
        }
    }
    v.sort_by(|x, y| x.0.total_cmp(&y.0));
    v
}

pub fn read_catalog(out: &Path, t: &str) -> Result<StoredCatalog, String> {
    let d = cat_dir(out);
    let meta: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(d.join(format!("cat_{t}.json"))).map_err(|e| format!("cat_{t}.json: {e}"))?,
    )
    .map_err(|e| e.to_string())?;
    let mut c = StoredCatalog {
        a: meta["a"].as_f64().unwrap_or(0.0),
        n_side: meta["n_side"].as_u64().unwrap_or(0) as u32,
        box_size: meta["box"].as_f64().unwrap_or(0.0),
        ..Default::default()
    };
    let (h, rows) = read_csv(&d.join(format!("subs_{t}.csv")))?;
    let (ig, ic, inb, ix, iv, ivm) =
        (col(&h, "gid")?, col(&h, "is_central")?, col(&h, "n_bound")?, col(&h, "x")?, col(&h, "vx")?, col(&h, "vmax")?);
    let p = |s: &str| s.parse::<f64>().unwrap_or(f64::NAN);
    for r in &rows {
        c.group.push(r[ig].parse().map_err(|_| "bad gid")?);
        c.is_central.push(r[ic] == "1");
        c.n_bound.push(r[inb].parse().map_err(|_| "bad n_bound")?);
        c.pos.push([p(&r[ix]), p(&r[ix + 1]), p(&r[ix + 2])]);
        c.vel.push([p(&r[iv]), p(&r[iv + 1]), p(&r[iv + 2])]);
        c.vmax.push(p(&r[ivm]));
    }
    let (h, rows) = read_csv(&d.join(format!("groups_{t}.csv")))?;
    let (inf, icen, iinc, i2c, i2m) = (col(&h, "n_fof")?, col(&h, "central_sid")?, col(&h, "m_incl")?, col(&h, "m200c")?, col(&h, "m200m")?);
    for r in &rows {
        c.g_nfof.push(r[inf].parse().map_err(|_| "bad n_fof")?);
        let cen: i64 = r[icen].parse().map_err(|_| "bad central")?;
        c.g_central.push(if cen < 0 { NONE } else { cen as u32 });
        c.g_incl.push(r[iinc].parse().map_err(|_| "bad m_incl")?);
        c.g_m200c.push(r[i2c].parse().map_err(|_| "bad m200c")?);
        c.g_m200m.push(r[i2m].parse().map_err(|_| "bad m200m")?);
    }
    let b = std::fs::read(d.join(format!("tracers_{t}.bin"))).map_err(|e| format!("tracers_{t}: {e}"))?;
    if b.len() < 16 || &b[0..8] != b"S3DTRAC1" {
        return Err(format!("tracers_{t}.bin: bad magic"));
    }
    let ns = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
    let ntr = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
    if ns != c.n_bound.len() {
        return Err(format!("tracers_{t}.bin: {ns} subs, csv has {}", c.n_bound.len()));
    }
    let all = read_u32s(&b[16..16 + 4 * ns * ntr]);
    c.tracers = all.chunks(ntr.max(1)).take(ns).map(|ch| ch.iter().copied().filter(|&x| x != NONE).collect()).collect();
    let b = std::fs::read(d.join(format!("maps_{t}.bin"))).map_err(|e| format!("maps_{t}: {e}"))?;
    if b.len() < 16 || (&b[0..8] != b"S3DMAPS1" && &b[0..8] != b"S3DMAPS2") {
        return Err(format!("maps_{t}.bin: bad magic"));
    }
    let n = u64::from_le_bytes(b[8..16].try_into().unwrap()) as usize;
    if &b[0..8] == b"S3DMAPS1" {
        c.sub_of_id = read_u32s(&b[16..16 + 4 * n]);
        c.group_of_id = read_u32s(&b[16 + 4 * n..16 + 8 * n]);
    } else {
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let mut o = 16;
        let nc = u32_at(o) as usize;
        o += 4;
        let mut covers = Vec::with_capacity(nc);
        for _ in 0..nc {
            let l = u32_at(o) as usize;
            covers.push(String::from_utf8_lossy(&b[o + 4..o + 4 + l]).to_string());
            o += 4 + l;
        }
        let ne = u64::from_le_bytes(b[o..o + 8].try_into().unwrap()) as usize;
        o += 8;
        c.sub_of_id = vec![NONE; n];
        c.group_of_id = vec![NONE; n];
        for e in 0..ne {
            let p = o + 12 * e;
            let id = u32_at(p) as usize;
            c.sub_of_id[id] = u32_at(p + 4);
            c.group_of_id[id] = u32_at(p + 8);
        }
        c.map_covers = Some(covers);
    }
    Ok(c)
}
