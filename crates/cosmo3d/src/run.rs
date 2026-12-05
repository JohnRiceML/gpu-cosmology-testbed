//! Experiment runner: ICs -> adaptive KDK in a -> 32 snapshots (+ P(k) csv, run log).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Instant;

use crate::cosmology::{self, Growth, Linear, Params};
use crate::fft3::Fft3;
use crate::gpu::{self, Particle, PmMode, Setup, Sim};
use crate::ic::{self, IcOrder};
use crate::pk;
use crate::snapshot::{self, Header};

#[derive(Clone, Debug)]
pub struct RunCfg {
    pub n: u32,
    pub box_l: f64,
    pub seed: u64,
    /// M_hm in units of THIS run's particle mass (0 = CDM)
    pub mhm_mp: f64,
    /// M_hm in units of the reference (128³) particle mass, for the labels (0 = CDM)
    pub mhm_ref: f64,
    pub out: PathBuf,
    pub ic: IcOrder,
    pub a_init: f64,
    pub a_final: f64,
    pub eta: f64,
    pub max_dlna: f64,
    pub pm_mode: PmMode,
    pub snaps: Vec<f64>,
    pub eps_frac: f64,
    pub pk_every_snapshot: bool,
    /// stop after this many steps (benchmarks; 0 = no limit)
    pub max_steps: u64,
    /// pause before a snapshot while undeleted (finder backlog) snapshots exceed this
    pub max_backlog_gb: f64,
    /// pause before a snapshot while the drive would fall below this
    pub min_free_gb: f64,
    /// final-products directory (meta.json, logs, P(k))
    pub products: Option<PathBuf>,
}

impl RunCfg {
    pub fn new(n: u32, box_l: f64, seed: u64, mhm_mp: f64, out: PathBuf) -> Self {
        Self {
            n,
            box_l,
            seed,
            mhm_mp,
            mhm_ref: mhm_mp,
            out,
            ic: IcOrder::Lpt2,
            a_init: 1.0 / 64.0,
            a_final: 1.0,
            eta: 0.025,
            max_dlna: 0.025,
            pm_mode: PmMode::Gpu,
            snaps: science_snapshots(),
            eps_frac: 1.0 / 30.0,
            pk_every_snapshot: true,
            max_steps: 0,
            max_backlog_gb: 4.0,
            min_free_gb: 15.5,
            products: None,
        }
    }
}

/// 32 snapshots log-spaced in a from 0.1 to 1.0 (both included).
pub fn science_snapshots() -> Vec<f64> {
    (0..32).map(|i| if i == 31 { 1.0 } else { 0.1 * 10f64.powf(i as f64 / 31.0) }).collect()
}

pub fn git_hash() -> String {
    std::process::Command::new("git")
        .args(["rev-parse", "--short=12", "HEAD"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown (not a git checkout)".into())
}

pub struct Model {
    pub p: Params,
    pub growth: Growth,
    pub lin: Linear,
    pub m_p: f64,
    pub m_hm: f64,
    pub k_hm: f64,
    pub alpha: f64,
}

pub fn model(n: u32, box_l: f64, mhm_mp: f64) -> Model {
    let mut p = Params::default();
    // validation only: COSMO3D_SIGMA8 overrides sigma8 (linear-growth tests at tiny amplitude)
    if let Some(s) = std::env::var("COSMO3D_SIGMA8").ok().and_then(|v| v.parse().ok()) {
        p.sigma8 = s;
    }
    let growth = Growth::new(&p);
    let m_p = p.particle_mass(box_l, n);
    let (m_hm, k_hm, alpha) = if mhm_mp > 0.0 {
        let m = mhm_mp * m_p;
        let k = cosmology::khm_for_mass(&p, m);
        (m, k, cosmology::wdm_alpha_for_khm(k))
    } else {
        (0.0, 0.0, 0.0)
    };
    let lin = Linear::new(p, alpha);
    Model { p, growth, lin, m_p, m_hm, k_hm, alpha }
}

pub fn initial_state(cfg: &RunCfg, m: &Model) -> (Vec<Particle>, ic::IcOut) {
    let ico = ic::generate(cfg.n as usize, cfg.box_l, cfg.seed, &m.lin, &m.growth, cfg.a_init, cfg.ic);
    let parts = ico.disp.iter().zip(&ico.mom).map(|(d, p)| Particle { pos: [d[0], d[1], d[2], 0.0], vel: [p[0], p[1], p[2], 0.0] }).collect();
    (parts, ico)
}

struct SnapJob {
    a: f64,
    step: u32,
    parts: Vec<Particle>,
}

pub struct RunSummary {
    pub steps: u64,
    pub wall: f64,
    pub ic_time: f64,
    pub timing: gpu::Timing,
    pub writer_time: f64,
}

fn log_line(f: &mut std::fs::File, s: &str) {
    let _ = writeln!(f, "{s}");
    let _ = f.flush();
    eprintln!("{s}");
}

pub fn run(cfg: &RunCfg) -> RunSummary {
    let t_start = Instant::now();
    std::fs::create_dir_all(&cfg.out).expect("create out dir");
    let m = model(cfg.n, cfg.box_l, cfg.mhm_mp);
    let mut logf = std::fs::File::create(cfg.out.join("run.log")).expect("run.log");
    let git = git_hash();
    log_line(&mut logf, &format!("cosmo3d run: n={} L={} seed={} mhm_mp={} (ref {}) ic={:?} a_init={} eta={} pm={:?} git={}", cfg.n, cfg.box_l, cfg.seed, cfg.mhm_mp, cfg.mhm_ref, cfg.ic, cfg.a_init, cfg.eta, cfg.pm_mode, git));
    log_line(&mut logf, &format!("m_p={:.4e} Msun/h  M_hm={:.4e}  k_hm={:.4}  alpha={:.5} Mpc/h  sigma8(lin,z=0)={:.4}", m.m_p, m.m_hm, m.k_hm, m.alpha, m.lin.sigma_r(8.0, 0.0)));

    let t_ic = Instant::now();
    let (parts, ico) = initial_state(cfg, &m);
    let ic_time = t_ic.elapsed().as_secs_f64();
    log_line(&mut logf, &format!("ICs ({:?}) in {:.2} s: rms Psi1={:.4} rms Psi2={:.5} max |Psi|={:.4} Mpc/h (spacing {:.4})", cfg.ic, ic_time, ico.rms_disp1, ico.rms_disp2, ico.max_disp, cfg.box_l / cfg.n as f64));
    drop(ico);

    let mut setup = Setup::new(cfg.n, cfg.box_l, m.p.omega_m);
    setup.eps = cfg.eps_frac * cfg.box_l / cfg.n as f64;
    setup.pm_mode = cfg.pm_mode;
    if std::env::var("COSMO3D_NOPP").is_ok() {
        setup.pp = false; // validation only: pure PM
    }
    let gpu = gpu::init_gpu();
    log_line(&mut logf, &format!("GPU: {}", gpu.info));
    log_line(&mut logf, &format!("mesh {}^3, r_s={:.5} r_cut={:.5} chain_n={} eps={:.5} Mpc/h (Plummer)", setup.mesh, setup.rs(), setup.r_cut(), setup.chain_n(), setup.eps));
    let np = cfg.n.pow(3);
    let mut sim = Sim::new(gpu, setup.clone(), np);
    sim.upload(&parts);

    let pk_mesh = (2 * cfg.n as usize).min(256);
    let header = |a: f64, step: u32| Header {
        n_side: cfg.n,
        box_l: cfg.box_l,
        a,
        omega_m: m.p.omega_m,
        omega_l: m.p.omega_l,
        h: m.p.h,
        m_p: m.m_p,
        eps: setup.eps,
        seed: cfg.seed,
        mhm_mp: cfg.mhm_mp,
        step,
    };
    let extra = format!(
        ",\n  \"git\": \"{}\",\n  \"m_hm_msun_h\": {:e},\n  \"m_hm_mp_ref128\": {},\n  \"k_hm\": {},\n  \"wdm_alpha\": {},\n  \"ic\": \"{:?}\",\n  \"a_init\": {},\n  \"mesh\": {},\n  \"r_s\": {},\n  \"r_cut\": {},\n  \"omega_b\": {},\n  \"sigma8\": {},\n  \"n_s\": {}",
        git, m.m_hm, cfg.mhm_ref, m.k_hm, m.alpha, cfg.ic, cfg.a_init, setup.mesh, setup.rs(), setup.r_cut(), m.p.omega_b, m.p.sigma8, m.p.n_s
    );

    // writer thread: snapshot files + P(k)
    let (tx, rx) = mpsc::sync_channel::<SnapJob>(1);
    let out = cfg.out.clone();
    let cfgw = cfg.clone();
    let lin_w = m.lin.clone();
    let growth_w = m.growth.clone();
    let header_w = header(0.0, 0);
    let extra_w = extra.clone();
    let dump_state = std::env::var("COSMO3D_DUMP_STATE").is_ok();
    let writer = std::thread::spawn(move || {
        let fft = Fft3::<f32>::new(pk_mesh);
        let mut busy = 0.0;
        let mut lines = Vec::new();
        for job in rx {
            let t = Instant::now();
            let a = job.a.abs();
            if dump_state {
                // validation only: raw GPU state (f32 displacement s = x - q, momentum p), 32 B/particle
                let mut b = Vec::with_capacity(job.parts.len() * 32);
                for p in &job.parts {
                    for v in p.pos.iter().chain(p.vel.iter()) {
                        b.extend_from_slice(&v.to_le_bytes());
                    }
                }
                let _ = std::fs::write(out.join(format!("state_a{a:.4}.bin")), b);
            }
            let (pos, vel) = snapshot::to_phys(&job.parts, cfgw.n, cfgw.box_l, a);
            drop(job.parts);
            if job.a > 0.0 {
                let mut h = header_w.clone();
                h.a = job.a;
                h.step = job.step;
                let _ = snapshot::write(&out, &h, &pos, &vel, &extra_w).map_err(|e| eprintln!("snapshot write failed: {e}"));
            }
            if cfgw.pk_every_snapshot || job.a < 0.0 {
                let mut bins = pk::power(&pos, pk_mesh, cfgw.box_l, 40, &fft);
                let d = growth_w.d(a);
                for b in &mut bins {
                    b.p_lin = lin_w.pk(b.k) * d * d;
                }
                let shot = cfgw.box_l.powi(3) / (cfgw.n as f64).powi(3);
                let _ = pk::write_csv(&out.join(format!("pk_a{a:.4}.csv")), &bins, shot);
                if let Some(b) = bins.first() {
                    lines.push(format!("a={a:.4} k0={:.4} P/Plin={:.4}", b.k, b.p / b.p_lin));
                }
            }
            busy += t.elapsed().as_secs_f64();
        }
        (busy, lines)
    });
    // IC power spectrum (a < 0 flags "no snapshot file")
    tx.send(SnapJob { a: -cfg.a_init, step: 0, parts: parts.clone() }).unwrap();
    drop(parts);

    let mut steps_csv = std::fs::File::create(cfg.out.join("steps.csv")).unwrap();
    let _ = writeln!(steps_csv, "step,a,dlna,g_max,p_max,wall_s,pm_s,pp_sort_s,pp_force_s,cpu_fft_s");
    let mut a = cfg.a_init;
    let mut a_half = cfg.a_init;
    let mut snaps: Vec<f64> = cfg.snaps.iter().copied().filter(|&s| s > cfg.a_init && s <= cfg.a_final + 1e-12).collect();
    let mut last_dl = 0.005f64;
    let mut stats: Option<gpu::StepStats> = None;
    let mut step: u64 = 0;
    let eps = setup.eps;
    let t_loop = Instant::now();
    let snap_bytes = 128 + 28 * (np as u64);
    let mut disk_wait = 0.0;
    loop {
        let snapshot_now = snaps.first().is_some_and(|&t| (t - a).abs() <= 1e-9 * t);
        let final_step = a >= cfg.a_final * (1.0 - 1e-12);
        if snapshot_now {
            let w = wait_for_disk(&cfg.out, snap_bytes, cfg.max_backlog_gb, cfg.min_free_gb, &mut logf);
            disk_wait += w;
        }
        let ts = Instant::now();
        let tim0 = sim.timing.clone();
        if final_step {
            let k1 = m.p.kick(a_half, a);
            let (st, snap) = sim.step(k1, 0.0, Some(0.0), f64::MAX);
            stats = Some(st);
            if snapshot_now {
                snaps.remove(0);
                tx.send(SnapJob { a, step: step as u32, parts: snap.unwrap() }).unwrap();
            }
            step += 1;
            break;
        }
        // adaptive step: displacement under the maximum acceleration <= eta * eps
        let want = match stats {
            Some(s) if s.g_max > 0.0 => {
                let dt = (2.0 * cfg.eta * eps * a * a * a / s.g_max).sqrt();
                dt * m.p.e(a)
            }
            _ => 0.005,
        };
        let mut dl = want.min(last_dl * 1.25).min(cfg.max_dlna);
        let next_target = snaps.iter().copied().find(|&t| t > a * (1.0 + 1e-12)).unwrap_or(cfg.a_final).min(cfg.a_final);
        let to_target = (next_target / a).ln();
        // land exactly on the next target; avoid a sliver step just before it
        if dl >= to_target {
            dl = to_target;
        } else if to_target < 1.3 * dl {
            dl = 0.5 * to_target;
        }
        let a_next = if dl == to_target { next_target } else { a * dl.exp() };
        last_dl = (a_next / a).ln();
        let a_half_next = (a * a_next).sqrt();
        let drift = m.p.drift(a, a_next);
        let (st, snap) = if snapshot_now {
            sim.step(m.p.kick(a_half, a), drift, Some(m.p.kick(a, a_half_next)), f64::MAX)
        } else {
            sim.step(m.p.kick(a_half, a_half_next), drift, None, f64::MAX)
        };
        if snapshot_now {
            snaps.remove(0);
            tx.send(SnapJob { a, step: step as u32, parts: snap.unwrap() }).unwrap();
        }
        let ti = &sim.timing;
        let _ = writeln!(
            steps_csv,
            "{step},{a:.7},{:.6},{:.5e},{:.5e},{:.4},{:.4},{:.4},{:.4},{:.4}",
            last_dl,
            st.g_max,
            st.p_max,
            ts.elapsed().as_secs_f64(),
            ti.pm - tim0.pm,
            ti.pp_sort - tim0.pp_sort,
            ti.pp_force - tim0.pp_force,
            ti.cpu_fft - tim0.cpu_fft
        );
        stats = Some(st);
        a = a_next;
        a_half = a_half_next;
        step += 1;
        if step % 50 == 0 {
            let _ = steps_csv.flush();
            log_line(&mut logf, &format!("step {step} a={a:.5} dlna={last_dl:.5} g_max={:.3e} elapsed {:.1} s", st.g_max, t_loop.elapsed().as_secs_f64()));
        }
        if cfg.max_steps > 0 && step >= cfg.max_steps {
            log_line(&mut logf, &format!("stopping after max_steps={} at a={a:.5}", cfg.max_steps));
            break;
        }
    }
    let _ = steps_csv.flush();
    drop(tx);
    let tw = Instant::now();
    let (writer_busy, lines) = writer.join().unwrap();
    let writer_wait = tw.elapsed().as_secs_f64();
    let wall = t_start.elapsed().as_secs_f64();
    let ti = sim.timing.clone();
    for l in &lines {
        log_line(&mut logf, &format!("P(k) lowest bin: {l}"));
    }
    log_line(
        &mut logf,
        &format!(
            "done: {} steps, wall {:.1} s (loop {:.1} s); PM(gpu) {:.1} s, CPU FFT {:.1} s, upload {:.1} s, PP sort {:.1} s, PP force {:.1} s, integrate+stats {:.1} s, snapshot readback {:.1} s; writer busy {:.1} s (final wait {:.1} s); last g_max={:.3e}",
            step,
            wall,
            t_loop.elapsed().as_secs_f64(),
            ti.pm,
            ti.cpu_fft,
            ti.upload,
            ti.pp_sort,
            ti.pp_force,
            ti.integrate,
            ti.snapshot,
            writer_busy,
            writer_wait,
            stats.map(|s| s.g_max).unwrap_or(0.0)
        ),
    );
    let meta = format!(
        "{{\n  \"n\": {},\n  \"box\": {},\n  \"seed\": {},\n  \"m_p\": {:e},\n  \"m_hm_mp\": {},\n  \"m_hm_mp_ref128\": {},\n  \"m_hm\": {:e},\n  \"k_hm\": {},\n  \"wdm_alpha\": {},\n  \"softening\": {},\n  \"mesh\": {},\n  \"r_s\": {},\n  \"r_cut\": {},\n  \"chain_n\": {},\n  \"ic\": \"{:?}\",\n  \"a_init\": {},\n  \"eta\": {},\n  \"max_dlna\": {},\n  \"pm_mode\": \"{:?}\",\n  \"steps\": {},\n  \"wall_s\": {:.2},\n  \"ic_s\": {:.2},\n  \"pm_gpu_s\": {:.2},\n  \"cpu_fft_s\": {:.2},\n  \"upload_s\": {:.2},\n  \"pp_sort_s\": {:.2},\n  \"pp_force_s\": {:.2},\n  \"integrate_s\": {:.2},\n  \"snapshot_readback_s\": {:.2},\n  \"writer_busy_s\": {:.2},\n  \"git\": \"{}\"\n}}\n",
        cfg.n, cfg.box_l, cfg.seed, m.m_p, cfg.mhm_mp, cfg.mhm_ref, m.m_hm, m.k_hm, m.alpha, setup.eps, setup.mesh, setup.rs(), setup.r_cut(), setup.chain_n(), cfg.ic, cfg.a_init, cfg.eta, cfg.max_dlna, cfg.pm_mode, step, wall, ic_time, ti.pm, ti.cpu_fft, ti.upload, ti.pp_sort, ti.pp_force, ti.integrate, ti.snapshot, writer_busy, git
    );
    let _ = std::fs::write(cfg.out.join("run_meta.json"), meta);
    log_line(&mut logf, &format!("waited {disk_wait:.1} s for disk / finder backlog before snapshots"));
    if let Some(prod) = &cfg.products {
        let _ = std::fs::create_dir_all(prod);
        let model = if cfg.mhm_mp > 0.0 { "WDM" } else { "CDM" };
        let mj = format!(
            "{{\n  \"model\": \"{model}\",\n  \"m_hm_mp\": {},\n  \"m_hm_mp_ref128\": {},\n  \"m_hm_msun_h\": {:e},\n  \"k_hm_h_mpc\": {},\n  \"transfer_alpha_mpc_h\": {},\n  \"transfer_nu\": {},\n  \"seed\": {},\n  \"box_mpc_h\": {},\n  \"n_side\": {},\n  \"particle_mass_msun_h\": {:e},\n  \"softening_mpc_h_plummer\": {},\n  \"omega_m\": {},\n  \"omega_l\": {},\n  \"omega_b\": {},\n  \"h\": {},\n  \"sigma8\": {},\n  \"n_s\": {},\n  \"transfer\": \"Eisenstein-Hu 1998 no-wiggle x Viel 2005\",\n  \"ic\": \"{:?} at a = {}\",\n  \"steps\": {},\n  \"wall_s\": {:.1},\n  \"snapshot_dir\": \"{}\",\n  \"git\": \"{}\"\n}}\n",
            cfg.mhm_mp, cfg.mhm_ref, m.m_hm, m.k_hm, m.alpha, cosmology::WDM_NU, cfg.seed, cfg.box_l, cfg.n, m.m_p, setup.eps, m.p.omega_m, m.p.omega_l, m.p.omega_b, m.p.h, m.p.sigma8, m.p.n_s, cfg.ic, cfg.a_init, step, wall, cfg.out.display().to_string().replace('\\', "/"), git
        );
        let _ = std::fs::write(prod.join("meta.json"), mj);
        if let Ok(rd) = std::fs::read_dir(&cfg.out) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().to_string();
                if name.ends_with(".csv") || name == "run.log" || name == "run_meta.json" {
                    let _ = std::fs::copy(e.path(), prod.join(&name));
                }
            }
        }
    }
    if cfg.max_steps == 0 {
        let _ = std::fs::write(cfg.out.join("COMPLETE"), b"complete\n");
    }
    RunSummary { steps: step, wall, ic_time, timing: ti, writer_time: writer_busy }
}

/// Free bytes on the drive holding `dir` (PowerShell; called once per snapshot).
pub fn free_bytes(dir: &Path) -> Option<u64> {
    let p = std::fs::canonicalize(dir).ok()?;
    let s = p.to_string_lossy().to_string();
    let drive = s.trim_start_matches(r"\\?\").chars().next()?;
    let out = std::process::Command::new("powershell")
        .args(["-NoProfile", "-Command", &format!("(Get-PSDrive {drive}).Free")])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

/// Bytes of snapshot .bin files in `dir` that the finder will still read and delete (kept
/// epochs a ~ 1.0 and 0.5 excluded).
pub fn backlog_bytes(dir: &Path) -> u64 {
    let mut s = 0;
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let n = e.file_name().to_string_lossy().to_string();
            let Some(a) = n.strip_prefix("snap_a").and_then(|r| r.strip_suffix(".bin")).and_then(|r| r.parse::<f64>().ok()) else { continue };
            if (a / 1.0f64).ln().abs() < 0.036 || (a / 0.5f64).ln().abs() < 0.036 {
                continue;
            }
            s += e.metadata().map(|m| m.len()).unwrap_or(0);
        }
    }
    s
}

/// Block until writing `need` more bytes keeps the finder backlog <= max_backlog_gb and the
/// drive above min_free_gb. Returns the seconds waited.
fn wait_for_disk(dir: &Path, need: u64, max_backlog_gb: f64, min_free_gb: f64, logf: &mut std::fs::File) -> f64 {
    let t = Instant::now();
    let mut warned = false;
    loop {
        let backlog = backlog_bytes(dir);
        let free = free_bytes(dir).unwrap_or(u64::MAX);
        let ok_backlog = (backlog + need) as f64 <= max_backlog_gb * 1e9;
        let ok_free = (free as f64) - (need as f64) >= min_free_gb * 1e9;
        if ok_backlog && ok_free {
            break;
        }
        if !warned {
            log_line(logf, &format!("disk guard: backlog {:.2} GB, free {:.2} GB -> waiting", backlog as f64 / 1e9, free as f64 / 1e9));
            warned = true;
        }
        std::thread::sleep(std::time::Duration::from_secs(5));
    }
    t.elapsed().as_secs_f64()
}

/// Byte comparison of every snapshot .bin in two directories.
pub fn compare_dirs(a: &Path, b: &Path) -> (usize, usize) {
    let mut same = 0;
    let mut diff = 0;
    let mut names: Vec<_> = std::fs::read_dir(a).unwrap().filter_map(|e| e.ok()).map(|e| e.file_name()).filter(|n| n.to_string_lossy().ends_with(".bin")).collect();
    names.sort();
    for n in names {
        let x = std::fs::read(a.join(&n)).unwrap();
        let y = std::fs::read(b.join(&n)).unwrap_or_default();
        if x == y {
            same += 1;
        } else {
            diff += 1;
            eprintln!("DIFFER: {}", n.to_string_lossy());
        }
    }
    (same, diff)
}
