//! `COSMO3D1` snapshots (see docs/3d_check_spec.md). Little-endian, fixed 128-byte header,
//! then `u32 id[N]`, `f32 pos[3N]` (comoving Mpc/h in [0, L)), `f32 vel[3N]` (peculiar,
//! physical km/s).
//!
//! Files are read fully into memory (not memory-mapped) so that they can be deleted right
//! after reading on Windows.

use rayon::prelude::*;
use std::path::{Path, PathBuf};

pub const MAGIC: &[u8; 8] = b"COSMO3D1";
pub const HEADER: usize = 128;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Header {
    pub version: u32,
    pub n_side: u32,
    pub n: u64,
    pub box_size: f64,
    pub a: f64,
    pub omega_m: f64,
    pub omega_l: f64,
    pub h: f64,
    pub particle_mass: f64,
    pub softening: f64,
    pub seed: u64,
    pub m_hm: f64,
    pub step: u32,
}

pub struct Snapshot {
    pub header: Header,
    pub ids: Vec<u32>,
    pub pos: Vec<[f32; 3]>,
    pub vel: Vec<[f32; 3]>,
}

fn f64_at(b: &[u8], o: usize) -> f64 {
    f64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

pub fn parse_header(b: &[u8]) -> Result<Header, String> {
    if b.len() < HEADER || &b[0..8] != MAGIC {
        return Err("not a COSMO3D1 file".into());
    }
    Ok(Header {
        version: u32_at(b, 8),
        n_side: u32_at(b, 12),
        n: u64_at(b, 16),
        box_size: f64_at(b, 24),
        a: f64_at(b, 32),
        omega_m: f64_at(b, 40),
        omega_l: f64_at(b, 48),
        h: f64_at(b, 56),
        particle_mass: f64_at(b, 64),
        softening: f64_at(b, 72),
        seed: u64_at(b, 80),
        m_hm: f64_at(b, 88),
        step: u32_at(b, 96),
    })
}

pub fn header_bytes(h: &Header) -> [u8; HEADER] {
    let mut b = [0u8; HEADER];
    b[0..8].copy_from_slice(MAGIC);
    b[8..12].copy_from_slice(&h.version.to_le_bytes());
    b[12..16].copy_from_slice(&h.n_side.to_le_bytes());
    b[16..24].copy_from_slice(&h.n.to_le_bytes());
    b[24..32].copy_from_slice(&h.box_size.to_le_bytes());
    b[32..40].copy_from_slice(&h.a.to_le_bytes());
    b[40..48].copy_from_slice(&h.omega_m.to_le_bytes());
    b[48..56].copy_from_slice(&h.omega_l.to_le_bytes());
    b[56..64].copy_from_slice(&h.h.to_le_bytes());
    b[64..72].copy_from_slice(&h.particle_mass.to_le_bytes());
    b[72..80].copy_from_slice(&h.softening.to_le_bytes());
    b[80..88].copy_from_slice(&h.seed.to_le_bytes());
    b[88..96].copy_from_slice(&h.m_hm.to_le_bytes());
    b[96..100].copy_from_slice(&h.step.to_le_bytes());
    b
}

/// Read only the header of a snapshot file.
pub fn read_header(path: &Path) -> Result<Header, String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut b = [0u8; HEADER];
    f.read_exact(&mut b).map_err(|e| format!("{}: {e}", path.display()))?;
    parse_header(&b).map_err(|e| format!("{}: {e}", path.display()))
}

fn read_f32x3(b: &[u8]) -> Vec<[f32; 3]> {
    b.par_chunks_exact(12)
        .map(|c| {
            [
                f32::from_le_bytes(c[0..4].try_into().unwrap()),
                f32::from_le_bytes(c[4..8].try_into().unwrap()),
                f32::from_le_bytes(c[8..12].try_into().unwrap()),
            ]
        })
        .collect()
}

/// Spec file stem for a snapshot at expansion factor a.
pub fn stem(a: f64) -> String {
    format!("snap_a{a:.4}")
}

impl Snapshot {
    pub fn read(path: &Path) -> Result<Snapshot, String> {
        let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let header = parse_header(&b).map_err(|e| format!("{}: {e}", path.display()))?;
        if header.version != 1 {
            return Err(format!("{}: unsupported version {}", path.display(), header.version));
        }
        let n = header.n as usize;
        if header.n_side as u64 * header.n_side as u64 * header.n_side as u64 != header.n {
            return Err(format!("{}: N != n_side^3", path.display()));
        }
        let need = HEADER + n * 28;
        if b.len() < need {
            return Err(format!("{}: truncated ({} of {need} bytes)", path.display(), b.len()));
        }
        let ids: Vec<u32> =
            b[HEADER..HEADER + 4 * n].par_chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let pos = read_f32x3(&b[HEADER + 4 * n..HEADER + 16 * n]);
        let vel = read_f32x3(&b[HEADER + 16 * n..HEADER + 28 * n]);
        if let Some(bad) = ids.par_iter().find_any(|&&i| i as u64 >= header.n) {
            return Err(format!("{}: particle id {bad} >= N", path.display()));
        }
        // Wrap positions into [0, L) defensively (f32 rounding can give exactly L).
        let l = header.box_size as f32;
        let pos = pos
            .into_par_iter()
            .map(|p| {
                let mut q = p;
                for c in q.iter_mut() {
                    let mut v = c.rem_euclid(l);
                    if v >= l {
                        v = 0.0;
                    }
                    *c = v;
                }
                q
            })
            .collect();
        Ok(Snapshot { header, ids, pos, vel })
    }

    /// Write a snapshot (tests and synthetic data): `.bin`, `.json`, then the `.done` marker,
    /// following the spec's naming `snap_a{a:.4}`. Returns the `.bin` path.
    pub fn write(&self, dir: &Path) -> std::io::Result<PathBuf> {
        let n = self.ids.len();
        assert_eq!(n as u64, self.header.n);
        let st = stem(self.header.a);
        let bin = dir.join(format!("{st}.bin"));
        let mut buf = Vec::with_capacity(HEADER + 28 * n);
        buf.extend_from_slice(&header_bytes(&self.header));
        for &i in &self.ids {
            buf.extend_from_slice(&i.to_le_bytes());
        }
        for arr in [&self.pos, &self.vel] {
            for p in arr.iter() {
                for c in p {
                    buf.extend_from_slice(&c.to_le_bytes());
                }
            }
        }
        std::fs::write(&bin, &buf)?;
        let h = &self.header;
        let meta = serde_json::json!({
            "version": h.version, "n_side": h.n_side, "N": h.n, "box": h.box_size, "a": h.a,
            "omega_m": h.omega_m, "omega_l": h.omega_l, "h": h.h, "particle_mass": h.particle_mass,
            "softening": h.softening, "seed": h.seed, "M_hm_particles": h.m_hm, "step": h.step,
            "git_hash": "synthetic"
        });
        std::fs::write(dir.join(format!("{st}.json")), serde_json::to_string_pretty(&meta).unwrap())?;
        std::fs::write(dir.join(format!("{st}.done")), b"ok\n")?;
        Ok(bin)
    }
}
