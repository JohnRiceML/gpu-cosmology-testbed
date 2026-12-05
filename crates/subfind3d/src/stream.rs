//! Streaming mode: run the finder concurrently with the simulation.
//!
//! A watcher polls a snapshot directory for `snap_a*.done` markers. Each new snapshot is read,
//! catalogued and written (`output`), then its `.bin` is deleted unless its a is one of the
//! kept values (default 1.0 and 0.5, matched within |ln(a/a_keep)| < 0.036, i.e. half the
//! spacing of 32 log-spaced snapshots between 0.1 and 1). After the final snapshot
//! (a >= `final_a`) the merger trees are built and `FINDER_DONE.json` is written.
//!
//! Resumable: a snapshot whose `cat_*.json` already exists is skipped. Per-snapshot timings,
//! CPU utilisation (process CPU time / wall / logical cores) and the lag behind the `.done`
//! marker go to `stream_log.csv`.

use crate::output;
use crate::snapshot::Snapshot;
use crate::{Params, cpu, find_catalog, tree};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

#[derive(Clone, Debug)]
pub struct StreamOpts {
    pub keep_a: Vec<f64>,
    pub delete: bool,
    pub poll_s: f64,
    /// Give up after this long without a new snapshot.
    pub idle_timeout_s: f64,
    pub final_a: f64,
    /// Exit after this many snapshots (testing), 0 = no limit.
    pub max_snaps: usize,
    /// Lean ID maps (v5): sparse link maps for intermediate snapshots, deleted after the trees
    /// are built; the final (a >= final_a) catalogue keeps its dense map.
    pub lean_maps: bool,
}

impl Default for StreamOpts {
    fn default() -> Self {
        StreamOpts { keep_a: vec![1.0, 0.5], delete: true, poll_s: 5.0, idle_timeout_s: 6.0 * 3600.0, final_a: 0.9995, max_snaps: 0, lean_maps: true }
    }
}

pub fn keep(a: f64, keep_a: &[f64]) -> bool {
    keep_a.iter().any(|&k| (a / k).ln().abs() < 0.036)
}

/// Pending snapshots of a directory: (a from the file name, tag, .bin path, .done mtime).
pub fn pending(snap_dir: &Path, out: &Path) -> Vec<(f64, String, PathBuf, SystemTime)> {
    let mut v = Vec::new();
    let Ok(rd) = std::fs::read_dir(snap_dir) else { return v };
    let cd = output::cat_dir(out);
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        let Some(t) = name.strip_prefix("snap_a").and_then(|r| r.strip_suffix(".done")) else { continue };
        let Ok(a) = t.parse::<f64>() else { continue };
        let tag = format!("a{t}");
        if cd.join(format!("cat_{tag}.json")).exists() {
            continue;
        }
        let bin = snap_dir.join(format!("snap_a{t}.bin"));
        if !bin.exists() {
            continue;
        }
        let mt = e.metadata().and_then(|m| m.modified()).unwrap_or(SystemTime::now());
        v.push((a, tag, bin, mt));
    }
    v.sort_by(|x, y| x.0.total_cmp(&y.0));
    v
}

/// Process one snapshot file into catalogues. Returns the log record.
pub fn process_file(bin: &Path, out: &Path, params: &Params, extra: serde_json::Value) -> Result<serde_json::Value, String> {
    process_file_lean(bin, out, params, extra, None)
}

/// Delete the link maps of every catalogue below `final_a` (after the trees are built).
/// Returns (files, bytes) removed.
pub fn prune_maps(out: &Path, final_a: f64) -> (usize, u64) {
    let (mut nf, mut nb) = (0, 0);
    for (a, t) in output::list_catalogs(out) {
        if a >= final_a {
            continue;
        }
        let p = output::cat_dir(out).join(format!("maps_{t}.bin"));
        let len = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
        if std::fs::remove_file(&p).is_ok() {
            nf += 1;
            nb += len;
        }
    }
    (nf, nb)
}

/// As [`process_file`]; with `lean_final_a = Some(final_a)` the maps are written lean
/// ([`output::lean_map_mode`]).
pub fn process_file_lean(bin: &Path, out: &Path, params: &Params, extra: serde_json::Value, lean_final_a: Option<f64>) -> Result<serde_json::Value, String> {
    let t0 = Instant::now();
    let c0 = cpu::process_cpu_seconds();
    let snap = Snapshot::read(bin)?;
    let read_s = t0.elapsed().as_secs_f64();
    let mut cat = find_catalog(&snap, params);
    drop(snap);
    let maps = match lean_final_a {
        Some(fa) => output::lean_map_mode(out, cat.header.a, fa),
        None => output::MapMode::Dense,
    };
    cat.timings.read_s = read_s;
    let tw = Instant::now();
    // write everything except cat json first, then the json with final timings
    cat.timings.wall_s = t0.elapsed().as_secs_f64();
    cat.timings.cpu_s = cpu::process_cpu_seconds() - c0;
    output::write_catalog_maps(out, &cat, params, extra.clone(), &maps).map_err(|e| e.to_string())?;
    cat.timings.write_s = tw.elapsed().as_secs_f64();
    cat.timings.wall_s = t0.elapsed().as_secs_f64();
    cat.timings.cpu_s = cpu::process_cpu_seconds() - c0;
    output::write_catalog_maps(out, &cat, params, extra, &maps).map_err(|e| e.to_string())?;
    let tm = &cat.timings;
    let ncores = cpu::logical_cores() as f64;
    Ok(serde_json::json!({
        "a": cat.header.a, "n_groups": cat.groups.len(), "n_subs": cat.subs.len(),
        "read_s": tm.read_s, "fof_s": tm.fof_s, "grid_s": tm.grid_s, "subfind_s": tm.subfind_s,
        "assemble_s": tm.assemble_s, "write_s": tm.write_s, "wall_s": tm.wall_s, "cpu_s": tm.cpu_s,
        "cpu_util": tm.cpu_s / (tm.wall_s.max(1e-9) * ncores),
        "largest_group": cat.groups.first().map_or(0, |g| g.n_fof),
    }))
}

fn log_line(out: &Path, rec: &serde_json::Value) {
    let p = out.join("stream_log.csv");
    let new = !p.exists();
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
        let keys = [
            "tag", "a", "lag_s", "idle_before_s", "read_s", "fof_s", "grid_s", "subfind_s", "assemble_s", "write_s",
            "wall_s", "cpu_s", "cpu_util", "n_groups", "n_subs", "largest_group", "deleted", "unix_time",
        ];
        if new {
            let _ = writeln!(f, "{}", keys.join(","));
        }
        let vals: Vec<String> = keys
            .iter()
            .map(|k| match &rec[*k] {
                serde_json::Value::String(s) => s.clone(),
                serde_json::Value::Null => String::new(),
                v => v.to_string(),
            })
            .collect();
        let _ = writeln!(f, "{}", vals.join(","));
    }
}

fn unix_now() -> f64 {
    SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

/// Watch one run's snapshot directory until its final snapshot is catalogued, then build trees.
pub fn watch_run(snap_dir: &Path, out: &Path, params: &Params, opts: &StreamOpts) -> Result<serde_json::Value, String> {
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let start = Instant::now();
    let cpu0 = cpu::process_cpu_seconds();
    let mut last_work = Instant::now();
    let mut idle_since = Instant::now();
    let mut n_done = 0usize;
    let mut busy_s = 0.0f64;
    let mut final_seen = output::list_catalogs(out).iter().any(|(a, _)| *a >= opts.final_a);
    eprintln!("[watch] {} -> {}", snap_dir.display(), out.display());
    while !final_seen {
        let pend = pending(snap_dir, out);
        if pend.is_empty() {
            if last_work.elapsed().as_secs_f64() > opts.idle_timeout_s {
                return Err(format!("idle timeout after {:.0} s waiting in {}", opts.idle_timeout_s, snap_dir.display()));
            }
            std::thread::sleep(Duration::from_secs_f64(opts.poll_s));
            continue;
        }
        for (a, tag, bin, mt) in pend {
            let idle = idle_since.elapsed().as_secs_f64();
            let lag = SystemTime::now().duration_since(mt).map(|d| d.as_secs_f64()).unwrap_or(0.0);
            let tb = Instant::now();
            let extra = serde_json::json!({"source": bin.display().to_string()});
            let mut rec = match process_file_lean(&bin, out, params, extra, opts.lean_maps.then_some(opts.final_a)) {
                Ok(r) => r,
                Err(e) => {
                    // a snapshot whose marker exists but cannot be read: report and stop
                    return Err(format!("{}: {e}", bin.display()));
                }
            };
            busy_s += tb.elapsed().as_secs_f64();
            let del = opts.delete && !keep(a, &opts.keep_a);
            if del && let Err(e) = std::fs::remove_file(&bin) {
                eprintln!("[watch] could not delete {}: {e}", bin.display());
            }
            rec["tag"] = serde_json::json!(tag);
            rec["lag_s"] = serde_json::json!(lag);
            rec["idle_before_s"] = serde_json::json!(idle);
            rec["deleted"] = serde_json::json!(del as u8);
            rec["unix_time"] = serde_json::json!(unix_now());
            log_line(out, &rec);
            eprintln!(
                "[watch] {tag}: {:.1} s wall, cpu util {:.2}, {} groups, {} subs{}",
                rec["wall_s"].as_f64().unwrap_or(0.0),
                rec["cpu_util"].as_f64().unwrap_or(0.0),
                rec["n_groups"],
                rec["n_subs"],
                if del { ", snapshot deleted" } else { ", snapshot kept" }
            );
            n_done += 1;
            last_work = Instant::now();
            idle_since = Instant::now();
            if a >= opts.final_a {
                final_seen = true;
            }
            if opts.max_snaps > 0 && n_done >= opts.max_snaps {
                return Ok(serde_json::json!({"stopped_after": n_done}));
            }
        }
    }
    let tt = Instant::now();
    let mut tinfo = tree::build_trees(out, params.n_tracers)?;
    if opts.lean_maps {
        let (nf, nb) = prune_maps(out, opts.final_a);
        tinfo["maps_pruned"] = serde_json::json!({"files": nf, "bytes": nb});
    }
    let wall = start.elapsed().as_secs_f64();
    let cpu_total = cpu::process_cpu_seconds() - cpu0;
    let summary = serde_json::json!({
        "snap_dir": snap_dir.display().to_string(), "snapshots_this_session": n_done,
        "wall_s": wall, "busy_s": busy_s, "tree_s": tt.elapsed().as_secs_f64(),
        "cpu_s": cpu_total, "cpu_util_while_busy": cpu_total / (busy_s.max(1e-9) * cpu::logical_cores() as f64),
        "trees": tinfo, "finished_unix": unix_now(),
    });
    std::fs::write(out.join("FINDER_DONE.json"), serde_json::to_string_pretty(&summary).unwrap()).map_err(|e| e.to_string())?;
    eprintln!("[watch] done: {summary}");
    Ok(summary)
}

/// Whether a run directory is opted in: its name matches one of the `include` patterns
/// (`*` wildcard, case-insensitive) or it contains a `FINDER_ENABLE` file. Other directories
/// (e.g. the simulation's own test runs) are never read or deleted from.
pub fn opted_in(dir: &Path, name: &str, include: &[String]) -> bool {
    if dir.join("FINDER_ENABLE").exists() {
        return true;
    }
    let n = name.to_ascii_lowercase();
    include.iter().any(|p| glob_match(&p.to_ascii_lowercase(), &n))
}

fn glob_match(p: &str, s: &str) -> bool {
    match p.split_once('*') {
        None => p == s,
        Some((head, rest)) => {
            if !s.starts_with(head) {
                return false;
            }
            let s = &s[head.len()..];
            if rest.is_empty() {
                return true;
            }
            (0..=s.len()).any(|i| s.is_char_boundary(i) && glob_match(rest, &s[i..]))
        }
    }
}

/// Watch a root directory whose subdirectories are runs; each opted-in run `<root>/<name>`
/// (see [`opted_in`]) is catalogued into `<out_root>/<name>/finder`. Snapshots are taken oldest marker first across
/// runs. Exits when `max_runs` runs are finished, when `<root>/STOP_FINDER` exists, or after
/// the idle timeout.
pub fn watch_root(
    root: &Path,
    out_root: &Path,
    params: &Params,
    opts: &StreamOpts,
    max_runs: usize,
    include: &[String],
) -> Result<(), String> {
    let mut finished: std::collections::BTreeSet<String> = Default::default();
    let mut last_work = Instant::now();
    let mut idle_since = Instant::now();
    eprintln!("[watch-root] {} -> {}", root.display(), out_root.display());
    loop {
        if root.join("STOP_FINDER").exists() {
            eprintln!("[watch-root] STOP_FINDER found");
            return Ok(());
        }
        let mut cand: Vec<(SystemTime, f64, String, String, PathBuf, PathBuf)> = Vec::new();
        if let Ok(rd) = std::fs::read_dir(root) {
            for e in rd.flatten() {
                if !e.path().is_dir() {
                    continue;
                }
                let name = e.file_name().to_string_lossy().to_string();
                if !opted_in(&e.path(), &name, include) {
                    continue;
                }
                let out = out_root.join(&name).join("finder");
                if out.join("FINDER_DONE.json").exists() {
                    finished.insert(name);
                    continue;
                }
                let done_final = output::list_catalogs(&out).iter().any(|(a, _)| *a >= opts.final_a);
                if done_final {
                    // final catalogue exists but trees not built (interrupted): build now
                    let ri = watch_run(&e.path(), &out, params, opts);
                    eprintln!("[watch-root] {name}: {:?}", ri.map(|_| "trees built"));
                    finished.insert(name);
                    continue;
                }
                for (a, tag, bin, mt) in pending(&e.path(), &out) {
                    cand.push((mt, a, tag, name.clone(), bin, out.clone()));
                }
            }
        }
        if max_runs > 0 && finished.len() >= max_runs {
            eprintln!("[watch-root] {} runs finished", finished.len());
            return Ok(());
        }
        if cand.is_empty() {
            if last_work.elapsed().as_secs_f64() > opts.idle_timeout_s {
                return Err("idle timeout".into());
            }
            std::thread::sleep(Duration::from_secs_f64(opts.poll_s));
            continue;
        }
        // oldest marker first; within a run increasing a (trees need order only at the end)
        cand.sort_by(|x, y| x.0.cmp(&y.0).then(x.1.total_cmp(&y.1)));
        let (mt, a, tag, name, bin, out) = cand.swap_remove(0);
        std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
        let idle = idle_since.elapsed().as_secs_f64();
        let lag = SystemTime::now().duration_since(mt).map(|d| d.as_secs_f64()).unwrap_or(0.0);
        let extra = serde_json::json!({"source": bin.display().to_string(), "run": name});
        match process_file_lean(&bin, &out, params, extra, opts.lean_maps.then_some(opts.final_a)) {
            Ok(mut rec) => {
                let del = opts.delete && !keep(a, &opts.keep_a);
                if del && let Err(e) = std::fs::remove_file(&bin) {
                    eprintln!("[watch-root] could not delete {}: {e}", bin.display());
                }
                rec["tag"] = serde_json::json!(tag);
                rec["lag_s"] = serde_json::json!(lag);
                rec["idle_before_s"] = serde_json::json!(idle);
                rec["deleted"] = serde_json::json!(del as u8);
                rec["unix_time"] = serde_json::json!(unix_now());
                log_line(&out, &rec);
                eprintln!(
                    "[watch-root] {name} {tag}: {:.1} s, cpu util {:.2}, lag {:.0} s, {} groups, {} subs",
                    rec["wall_s"].as_f64().unwrap_or(0.0),
                    rec["cpu_util"].as_f64().unwrap_or(0.0),
                    lag,
                    rec["n_groups"],
                    rec["n_subs"]
                );
                if a >= opts.final_a {
                    match tree::build_trees(&out, params.n_tracers) {
                        Ok(mut t) => {
                            if opts.lean_maps {
                                let (nf, nb) = prune_maps(&out, opts.final_a);
                                t["maps_pruned"] = serde_json::json!({"files": nf, "bytes": nb});
                            }
                            let s = serde_json::json!({"run": name, "trees": t, "finished_unix": unix_now()});
                            let _ = std::fs::write(out.join("FINDER_DONE.json"), serde_json::to_string_pretty(&s).unwrap());
                            eprintln!("[watch-root] {name}: trees {t}");
                        }
                        Err(e) => eprintln!("[watch-root] {name}: tree build failed: {e}"),
                    }
                    finished.insert(name);
                }
            }
            Err(e) => {
                eprintln!("[watch-root] {name} {tag}: {e} (will retry)");
                std::thread::sleep(Duration::from_secs_f64(opts.poll_s));
            }
        }
        last_work = Instant::now();
        idle_since = Instant::now();
    }
}
