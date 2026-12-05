//! cosmo3d: small 3D cosmological N-body (GPU P³M) for the 2D-paper cross-check.
//!
//!   cosmo3d run --n 128 --box 20 --seed 42 --mhm 3000 --out DIR
//!       [--mhm-ref M]  M_hm in units of the 128³ particle mass (overrides --mhm; keeps the
//!                      physical model fixed across resolutions: mhm = M (n/128)³)
//!       [--ic 2lpt|za] [--pm gpu|cpu] [--eta 0.025] [--max-dlna 0.025] [--max-steps K]
//!       [--a-final 1.0] [--snaps 32|list a1,a2,..] [--eps-frac 0.0333]
//!       [--products DIR] [--max-backlog-gb 4] [--min-free-gb 15.5]
//!   cosmo3d determinism --n 64 --box 20 --seed 1 --out DIR [--a-final 0.2]
//!   cosmo3d forcetest --n 128 --box 20 --pairs 400 --out CSV [--pm gpu|cpu]
//!   cosmo3d bench --snap FILE [--reps 5]
//!   cosmo3d fofcheck --snap FILE [--nmin 100]
//!   cosmo3d growthcheck --dir DIR [--aref 0.1] [--bins 4]
//!   cosmo3d gpuinfo

pub mod cosmology;
pub mod fft3;
pub mod fof;
pub mod gpu;
pub mod ic;
pub mod pk;
pub mod run;
pub mod snapshot;
pub mod validate;

use std::path::PathBuf;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn num<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    arg(args, name).map(|s| s.parse().unwrap_or_else(|_| panic!("bad value for {name}"))).unwrap_or(default)
}

fn need(args: &[String], name: &str) -> String {
    arg(args, name).unwrap_or_else(|| {
        eprintln!("missing {name}");
        std::process::exit(2)
    })
}

fn pm_mode(args: &[String]) -> gpu::PmMode {
    match arg(args, "--pm").as_deref() {
        Some("cpu") => gpu::PmMode::Cpu,
        _ => gpu::PmMode::Gpu,
    }
}

fn run_cfg(args: &[String]) -> run::RunCfg {
    let n: u32 = num(args, "--n", 128);
    let box_l: f64 = num(args, "--box", 20.0);
    let seed: u64 = num(args, "--seed", 42);
    let mut mhm: f64 = num(args, "--mhm", 0.0);
    // reference particle mass: 128³ in L = 20 Mpc/h (v5: ratio of particle masses, so that the
    // 256³ / L = 40 box, whose m_p equals the reference, gets ref = own; for L = 20 this is the
    // v4 factor (128/n)³)
    let mp_ratio = (box_l / 20.0).powi(3) * (128.0 / n as f64).powi(3);
    let mut mhm_ref = mhm * mp_ratio;
    if let Some(r) = arg(args, "--mhm-ref") {
        mhm_ref = r.parse().unwrap();
        mhm = mhm_ref / mp_ratio;
    }
    let mut c = run::RunCfg::new(n, box_l, seed, mhm, PathBuf::from(need(args, "--out")));
    c.mhm_ref = mhm_ref;
    if arg(args, "--ic").as_deref() == Some("za") {
        c.ic = ic::IcOrder::Za;
        c.a_init = 1.0 / 128.0;
    }
    if let Some(z) = arg(args, "--a-init") {
        c.a_init = z.parse().unwrap();
    }
    c.pm_mode = pm_mode(args);
    c.eta = num(args, "--eta", c.eta);
    c.max_dlna = num(args, "--max-dlna", c.max_dlna);
    c.max_steps = num(args, "--max-steps", 0);
    c.a_final = num(args, "--a-final", 1.0);
    c.eps_frac = num(args, "--eps-frac", c.eps_frac);
    c.max_backlog_gb = num(args, "--max-backlog-gb", c.max_backlog_gb);
    c.min_free_gb = num(args, "--min-free-gb", c.min_free_gb);
    c.products = arg(args, "--products").map(PathBuf::from);
    if let Some(s) = arg(args, "--snaps") {
        if s != "32" {
            c.snaps = s.split(',').map(|x| x.parse().unwrap()).collect();
        }
    }
    if !c.snaps.iter().any(|&s| (s - c.a_final).abs() < 1e-12) {
        c.snaps.retain(|&s| s < c.a_final);
        c.snaps.push(c.a_final);
    }
    c
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("");
    match cmd {
        "run" => {
            let c = run_cfg(&args);
            let s = run::run(&c);
            println!("run finished: {} steps in {:.1} s", s.steps, s.wall);
        }
        "determinism" => {
            let mut c = run_cfg(&args);
            if arg(&args, "--snaps").is_none() {
                c.snaps = vec![0.1, 0.15, c.a_final];
            }
            let base = c.out.clone();
            let mut c1 = c.clone();
            c1.out = base.join("r1");
            let mut c2 = c.clone();
            c2.out = base.join("r2");
            let s1 = run::run(&c1);
            let s2 = run::run(&c2);
            let (same, diff) = run::compare_dirs(&c1.out, &c2.out);
            let msg = format!("determinism: {same} identical, {diff} different snapshot files ({} / {} steps)", s1.steps, s2.steps);
            println!("{msg}");
            let _ = std::fs::write(base.join("determinism.txt"), msg + "\n");
            if diff > 0 || same == 0 {
                std::process::exit(1);
            }
        }
        "forcetest" => {
            let n: u32 = num(&args, "--n", 128);
            let box_l: f64 = num(&args, "--box", 20.0);
            let pairs: usize = num(&args, "--pairs", 400);
            let out = PathBuf::from(need(&args, "--out"));
            let s = validate::force_test(n, box_l, pairs, &out, pm_mode(&args), args.iter().any(|a| a == "--subtract-self"));
            print!("{s}");
            let _ = std::fs::write(out.with_extension("txt"), s);
        }
        "bench" => {
            let reps: usize = num(&args, "--reps", 5);
            print!("{}", validate::bench(&PathBuf::from(need(&args, "--snap")), reps));
        }
        "fofcheck" => {
            let nmin: usize = num(&args, "--nmin", 100);
            print!("{}", validate::fof_check(&PathBuf::from(need(&args, "--snap")), nmin));
        }
        "growthcheck" => {
            let aref: f64 = num(&args, "--aref", 0.1);
            let nb: usize = num(&args, "--bins", 4);
            print!("{}", validate::growth_check(&PathBuf::from(need(&args, "--dir")), aref, nb));
        }
        "gpuinfo" => println!("{}", gpu::init_gpu().info),
        "modes" => {
            // cosmo3d modes --snap A --snap2 B: per-mode delta_k(B)/delta_k(A) for |m|^2 <= 6
            let sa = snapshot::read(&PathBuf::from(need(&args, "--snap"))).expect("read");
            let sb = snapshot::read(&PathBuf::from(need(&args, "--snap2"))).expect("read");
            let m: usize = num(&args, "--mesh", 2 * sa.h.n_side as usize);
            let fft = fft3::Fft3::<f32>::new(m);
            let dk = |s: &snapshot::Snap| {
                let rho = pk::cic_density(&s.pos, m, s.h.box_l);
                let norm = (m * m * m) as f64 / s.pos.len() as f64;
                let mut g: Vec<rustfft::num_complex::Complex32> = rho.iter().map(|&r| rustfft::num_complex::Complex32::new((r as f64 * norm - 1.0) as f32, 0.0)).collect();
                fft.forward(&mut g);
                g
            };
            let (ga, gb) = (dk(&sa), dk(&sb));
            for mz in 0..3usize {
                for my in 0..3usize {
                    for mx in 0..3usize {
                        let q = mx * mx + my * my + mz * mz;
                        if q == 0 || q > 6 {
                            continue;
                        }
                        let i = mx + m * (my + m * mz);
                        let r = gb[i] / ga[i];
                        println!("({mx},{my},{mz}) |m|^2={q} |ratio|={:.5} phase={:+.5} |dA|={:.3e}", r.norm(), r.arg(), ga[i].norm());
                    }
                }
            }
        }
        "pk" => {
            // cosmo3d pk --snap FILE --mesh M [--bins 40]: measured P(k) of a snapshot
            let s = snapshot::read(&PathBuf::from(need(&args, "--snap"))).expect("read");
            let m: usize = num(&args, "--mesh", 2 * s.h.n_side as usize);
            let nb: usize = num(&args, "--bins", 40);
            let fft = fft3::Fft3::<f32>::new(m);
            for b in pk::power(&s.pos, m, s.h.box_l, nb, &fft) {
                println!("{:.6e} {:.6e} {}", b.k, b.p, b.n_modes);
            }
        }
        _ => {
            eprintln!("usage: cosmo3d run|determinism|forcetest|bench|fofcheck|growthcheck|gpuinfo (see src/main.rs)");
            std::process::exit(2);
        }
    }
}
