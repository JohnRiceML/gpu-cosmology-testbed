//! subfind3d command line.
//!
//!   subfind3d process <snap.bin> --out DIR            catalogue one snapshot
//!   subfind3d watch --snap-dir D --out O              stream one run (process, delete, trees)
//!   subfind3d watch-root --root R --out-root O        stream every run directory under R
//!   subfind3d tree --out O                            (re)build trees from stored catalogues
//!   subfind3d synth --dir D [--seed S]                write a small synthetic COSMO3D1 series
//!
//! Common options: --threads N (default: all logical cores), --keep 1.0,0.5, --no-delete,
//!   --dense-maps (v4 behaviour: full ID maps for every snapshot, never pruned),
//! --poll SECONDS (5), --idle-timeout SECONDS (21600), --max-runs N, --max-snaps N,
//! --theta T (0.5), --final-a A (0.9995), --include cdm*,wdm* (watch-root: run directories
//! processed; a run directory containing FINDER_ENABLE is always processed, others never).

use std::path::PathBuf;
use subfind3d::{Params, stream, synth, tree};

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: subfind3d process|watch|watch-root|tree|synth ... (see source header)");
        std::process::exit(2);
    }
    let threads: usize = arg(&args, "--threads").and_then(|s| s.parse().ok()).unwrap_or(0);
    if threads > 0 {
        rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().expect("thread pool");
    }
    let mut params = Params::default();
    if let Some(t) = arg(&args, "--theta").and_then(|s| s.parse().ok()) {
        params.theta = t;
    }
    // v5.2 native-depth test: minimum particles of a bound subhalo and of a FoF group (default 20).
    if let Some(n) = arg(&args, "--nmin").and_then(|s| s.parse().ok()) {
        params.n_min = n;
    }
    let mut opts = stream::StreamOpts::default();
    if let Some(k) = arg(&args, "--keep") {
        opts.keep_a = k.split(',').filter_map(|x| x.trim().parse().ok()).collect();
    }
    opts.delete = !flag(&args, "--no-delete");
    opts.lean_maps = !flag(&args, "--dense-maps");
    if let Some(p) = arg(&args, "--poll").and_then(|s| s.parse().ok()) {
        opts.poll_s = p;
    }
    if let Some(p) = arg(&args, "--idle-timeout").and_then(|s| s.parse().ok()) {
        opts.idle_timeout_s = p;
    }
    if let Some(p) = arg(&args, "--final-a").and_then(|s| s.parse().ok()) {
        opts.final_a = p;
    }
    if let Some(p) = arg(&args, "--max-snaps").and_then(|s| s.parse().ok()) {
        opts.max_snaps = p;
    }
    let need = |name: &str| -> PathBuf {
        PathBuf::from(arg(&args, name).unwrap_or_else(|| {
            eprintln!("missing {name}");
            std::process::exit(2)
        }))
    };
    let res: Result<String, String> = match args[1].as_str() {
        "process" => {
            let bin = PathBuf::from(args.get(2).cloned().unwrap_or_default());
            let out = need("--out");
            std::fs::create_dir_all(&out).ok();
            stream::process_file(&bin, &out, &params, serde_json::json!({"source": bin.display().to_string()}))
                .map(|r| r.to_string())
        }
        "watch" => stream::watch_run(&need("--snap-dir"), &need("--out"), &params, &opts).map(|r| r.to_string()),
        "watch-root" => {
            let max_runs = arg(&args, "--max-runs").and_then(|s| s.parse().ok()).unwrap_or(0);
            let include: Vec<String> =
                arg(&args, "--include").unwrap_or_else(|| "cdm*,wdm*".into()).split(',').map(|x| x.trim().to_string()).collect();
            stream::watch_root(&need("--root"), &need("--out-root"), &params, &opts, max_runs, &include).map(|_| "ok".into())
        }
        "tree" => tree::build_trees(&need("--out"), params.n_tracers).map(|r| r.to_string()),
        "synth-clustered" => {
            let ns = arg(&args, "--n-side").and_then(|s| s.parse().ok()).unwrap_or(128);
            let dir = need("--dir");
            std::fs::create_dir_all(&dir).ok();
            synth::clustered(ns, 1).write(&dir).map(|p| p.display().to_string()).map_err(|e| e.to_string())
        }
        "synth-suite" => {
            let seed = arg(&args, "--seed").and_then(|s| s.parse().ok()).unwrap_or(7);
            let f: f64 = arg(&args, "--mass-factor").and_then(|s| s.parse().ok()).unwrap_or(1.0);
            let mhm: f64 = arg(&args, "--mhm").and_then(|s| s.parse().ok()).unwrap_or(0.0);
            synth::write_suite(&need("--dir"), seed, f, mhm).map(|_| "ok".into()).map_err(|e| e.to_string())
        }
        "synth" => {
            let seed = arg(&args, "--seed").and_then(|s| s.parse().ok()).unwrap_or(7);
            synth::write_series(&need("--dir"), seed).map(|v| format!("{v:?}")).map_err(|e| e.to_string())
        }
        other => Err(format!("unknown command {other}")),
    };
    match res {
        Ok(s) => println!("{s}"),
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}
