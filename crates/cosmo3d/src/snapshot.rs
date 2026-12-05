//! COSMO3D1 snapshot format (docs/3d_check_spec.md), little-endian:
//! 128-byte header, then u32 id[N], f32 pos[3N] (comoving Mpc/h in [0, L)), f32 vel[3N]
//! (peculiar velocity, km/s). Each `snap_a{a:.4}.bin` gets a `.json` twin and, when both are
//! completely written, a `.done` marker.

use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use crate::cosmology::VEL_UNIT_KMS;
use crate::gpu::Particle;

pub const MAGIC: &[u8; 8] = b"COSMO3D1";

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Header {
    pub n_side: u32,
    pub box_l: f64,
    pub a: f64,
    pub omega_m: f64,
    pub omega_l: f64,
    pub h: f64,
    pub m_p: f64,
    pub eps: f64,
    pub seed: u64,
    pub mhm_mp: f64,
    pub step: u32,
}

impl Header {
    pub fn bytes(&self) -> [u8; 128] {
        let mut b = [0u8; 128];
        let n = self.n_side as u64;
        b[0..8].copy_from_slice(MAGIC);
        b[8..12].copy_from_slice(&1u32.to_le_bytes());
        b[12..16].copy_from_slice(&self.n_side.to_le_bytes());
        b[16..24].copy_from_slice(&(n * n * n).to_le_bytes());
        for (o, v) in [(24, self.box_l), (32, self.a), (40, self.omega_m), (48, self.omega_l), (56, self.h), (64, self.m_p), (72, self.eps)] {
            b[o..o + 8].copy_from_slice(&v.to_le_bytes());
        }
        b[80..88].copy_from_slice(&self.seed.to_le_bytes());
        b[88..96].copy_from_slice(&self.mhm_mp.to_le_bytes());
        b[96..100].copy_from_slice(&self.step.to_le_bytes());
        b
    }
    pub fn parse(b: &[u8]) -> Result<Self, String> {
        if b.len() < 128 || &b[0..8] != MAGIC {
            return Err("not COSMO3D1".into());
        }
        let f = |o: usize| f64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        Ok(Self {
            n_side: u(12),
            box_l: f(24),
            a: f(32),
            omega_m: f(40),
            omega_l: f(48),
            h: f(56),
            m_p: f(64),
            eps: f(72),
            seed: u64::from_le_bytes(b[80..88].try_into().unwrap()),
            mhm_mp: f(88),
            step: u(96),
        })
    }
}

pub fn tag(a: f64) -> String {
    format!("snap_a{a:.4}")
}

/// Absolute positions in [0, L) (f32) and peculiar velocities (km/s) from the GPU state.
pub fn to_phys(parts: &[Particle], n: u32, box_l: f64, a: f64) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
    use rayon::prelude::*;
    let lat = box_l / n as f64;
    let nn = n as usize;
    let lf = box_l as f32;
    parts
        .par_iter()
        .enumerate()
        .map(|(i, p)| {
            let q = [(i % nn) as f64 * lat, ((i / nn) % nn) as f64 * lat, (i / (nn * nn)) as f64 * lat];
            let mut x = [0f32; 3];
            let mut v = [0f32; 3];
            for c in 0..3 {
                let mut y = q[c] + p.pos[c] as f64;
                y -= box_l * (y / box_l).floor();
                let mut yf = y as f32;
                if !(yf < lf) || yf < 0.0 {
                    yf = 0.0;
                }
                x[c] = yf;
                v[c] = (p.vel[c] as f64 / a * VEL_UNIT_KMS) as f32;
            }
            (x, v)
        })
        .unzip()
}

pub fn write(dir: &Path, h: &Header, pos: &[[f32; 3]], vel: &[[f32; 3]], json_extra: &str) -> std::io::Result<PathBuf> {
    let t = tag(h.a);
    let bin = dir.join(format!("{t}.bin"));
    {
        let f = std::fs::File::create(&bin)?;
        let mut w = BufWriter::with_capacity(8 << 20, f);
        w.write_all(&h.bytes())?;
        let n = pos.len() as u32;
        let ids: Vec<u32> = (0..n).collect();
        w.write_all(bytemuck::cast_slice(&ids))?;
        w.write_all(bytemuck::cast_slice(pos))?;
        w.write_all(bytemuck::cast_slice(vel))?;
        w.flush()?;
        w.get_ref().sync_all()?;
    }
    let n = h.n_side as u64;
    let json = format!(
        "{{\n  \"magic\": \"COSMO3D1\",\n  \"version\": 1,\n  \"n_side\": {},\n  \"n\": {},\n  \"box\": {},\n  \"a\": {},\n  \"omega_m\": {},\n  \"omega_l\": {},\n  \"h\": {},\n  \"particle_mass\": {:e},\n  \"softening\": {},\n  \"seed\": {},\n  \"m_hm_mp\": {},\n  \"step\": {}{}\n}}\n",
        h.n_side, n * n * n, h.box_l, h.a, h.omega_m, h.omega_l, h.h, h.m_p, h.eps, h.seed, h.mhm_mp, h.step, json_extra
    );
    std::fs::write(dir.join(format!("{t}.json")), json)?;
    std::fs::write(dir.join(format!("{t}.done")), b"done\n")?;
    Ok(bin)
}

pub struct Snap {
    pub h: Header,
    pub ids: Vec<u32>,
    pub pos: Vec<[f32; 3]>,
    pub vel: Vec<[f32; 3]>,
}

pub fn read(path: &Path) -> std::io::Result<Snap> {
    let mut b = Vec::new();
    std::fs::File::open(path)?.read_to_end(&mut b)?;
    let h = Header::parse(&b).map_err(std::io::Error::other)?;
    let n = (h.n_side as usize).pow(3);
    let o1 = 128 + 4 * n;
    let o2 = o1 + 12 * n;
    let ids = bytemuck::pod_collect_to_vec::<u8, u32>(&b[128..o1]);
    let pos = bytemuck::pod_collect_to_vec::<u8, [f32; 3]>(&b[o1..o2]);
    let vel = bytemuck::pod_collect_to_vec::<u8, [f32; 3]>(&b[o2..o2 + 12 * n]);
    Ok(Snap { h, ids, pos, vel })
}

/// GPU state (displacement from the lattice point, canonical momentum) from a snapshot.
pub fn to_state(s: &Snap) -> Vec<Particle> {
    let n = s.h.n_side as usize;
    let l = s.h.box_l;
    let lat = l / n as f64;
    let mut out = vec![Particle::default(); n * n * n];
    for (j, &id) in s.ids.iter().enumerate() {
        let i = id as usize;
        let q = [(i % n) as f64 * lat, ((i / n) % n) as f64 * lat, (i / (n * n)) as f64 * lat];
        let mut p = Particle::default();
        for c in 0..3 {
            let mut d = s.pos[j][c] as f64 - q[c];
            d -= l * (d / l + 0.5).floor();
            p.pos[c] = d as f32;
            p.vel[c] = (s.vel[j][c] as f64 * s.h.a / VEL_UNIT_KMS) as f32;
        }
        out[i] = p;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_roundtrip() {
        let h = Header { n_side: 128, box_l: 20.0, a: 0.5, omega_m: 0.3, omega_l: 0.7, h: 0.7, m_p: 3.1e8, eps: 0.005, seed: 42, mhm_mp: 3000.0, step: 77 };
        let b = h.bytes();
        assert_eq!(&b[100..128], &[0u8; 28]);
        assert_eq!(u64::from_le_bytes(b[16..24].try_into().unwrap()), 128u64.pow(3));
        assert_eq!(Header::parse(&b).unwrap(), h);
    }
}
