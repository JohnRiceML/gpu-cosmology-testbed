//! Tests with known answers on synthetic particle sets.

use crate::cosmo::Cosmo;
use crate::snapshot::Snapshot;
use crate::synth::{Builder, Rng, nfw, plummer};
use crate::*;

fn cosmo_a1(box_size: f64, n: u64, mp: f64, eps: f64) -> Cosmo {
    Cosmo { a: 1.0, omega_m: 0.3, omega_l: 0.7, h: 0.7, box_size, n_side: (n as f64).cbrt().round() as u32, n_total: n, mp, eps }
}

fn tmpdir(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("subfind3d_test_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn snapshot_roundtrip() {
    let mut rng = Rng::new(1);
    let mut b = Builder::new(5.0, 0.5, 1e9, 0.01);
    b.add_uniform(100, 30.0, &mut rng);
    let s = b.finish(30.0, &mut rng);
    let d = tmpdir("roundtrip");
    let p = s.write(&d).unwrap();
    assert!(d.join("snap_a0.5000.done").exists() && d.join("snap_a0.5000.json").exists());
    let r = Snapshot::read(&p).unwrap();
    assert_eq!(r.header, s.header);
    assert_eq!(r.ids, s.ids);
    assert_eq!(r.pos, s.pos);
    assert_eq!(r.vel, s.vel);
}

#[test]
fn fof_clumps_match_brute_force() {
    let mut rng = Rng::new(42);
    let l = 10.0;
    let mut pos: Vec<[f32; 3]> = Vec::new();
    // five Gaussian clumps, one straddling the periodic corner, plus sparse background
    let centres = [[2.0, 2.0, 2.0], [7.0, 3.0, 5.0], [5.0, 8.0, 1.0], [0.05, 9.95, 0.02], [5.0, 5.0, 5.0]];
    let sizes = [800usize, 400, 200, 300, 60];
    for (c, &n) in centres.iter().zip(&sizes) {
        for _ in 0..n {
            let p = [c[0] + 0.08 * rng.normal(), c[1] + 0.08 * rng.normal(), c[2] + 0.08 * rng.normal()];
            pos.push([p[0].rem_euclid(l) as f32, p[1].rem_euclid(l) as f32, p[2].rem_euclid(l) as f32]);
        }
    }
    for _ in 0..2000 {
        pos.push([(rng.uniform() * l) as f32, (rng.uniform() * l) as f32, (rng.uniform() * l) as f32]);
    }
    let link = 0.2 * l / (pos.len() as f64).cbrt();
    let g = fof::fof(&pos, l, link, 20);
    let gb = fof::fof_brute(&pos, l, link, 20);
    assert_eq!(g.len(), gb.len());
    for (k, b) in gb.iter().enumerate() {
        assert_eq!(g.group(k), &b[..], "group {k} differs");
    }
    assert_eq!(g.len(), 5, "expected the five clumps");
    // the corner clump is one group despite wrapping across all three faces
    let corner = g.offsets.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>();
    assert!(corner.iter().any(|&s| (295..=310).contains(&s)), "corner clump sizes {corner:?}");
    // deterministic across thread counts
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let g1 = pool.install(|| fof::fof(&pos, l, link, 20));
    assert_eq!(g1.members, g.members);
}

#[test]
fn barnes_hut_potential_accuracy() {
    let mut rng = Rng::new(3);
    let s = plummer(20000, 1e13, 0.1, 1.0, &mut rng);
    let p: Vec<[f32; 3]> = s.pos.iter().map(|q| [q[0] as f32, q[1] as f32, q[2] as f32]).collect();
    let eps2 = 1e-4;
    let direct = kdtree::inv_dist_sum_direct(&p, eps2);
    let bh = kdtree::KdTree::build(&p).inv_dist_sum(eps2, 0.5);
    let mut worst = 0.0f64;
    let mut sum2 = 0.0;
    for (d, b) in direct.iter().zip(&bh) {
        let e = (b / d - 1.0).abs();
        worst = worst.max(e);
        sum2 += e * e;
    }
    let rms = (sum2 / direct.len() as f64).sqrt();
    eprintln!("BH theta=0.5: rms rel err {rms:.2e}, max {worst:.2e}");
    assert!(rms < 2e-3 && worst < 1e-2, "rms {rms} max {worst}");
}

/// Plummer sphere (4000 particles) inside a uniform hot background: iterative unbinding must
/// keep the Plummer particles and drop the background. A cold shell at rest in comoving
/// coordinates far outside is unbound only because of the Hubble flow.
#[test]
fn plummer_unbinding_in_background() {
    let mut rng = Rng::new(11);
    let (n_p, m_tot, b) = (4000usize, 1e13, 0.1);
    let mp = m_tot / n_p as f64;
    let pl = plummer(n_p, m_tot, b, 10.0 * b, &mut rng);
    let mut pos: Vec<[f32; 3]> = Vec::new();
    let mut vel: Vec<[f32; 3]> = Vec::new();
    let cosmo = cosmo_a1(4.0, 32768, mp, 0.005);
    let ha = cosmo.hubble() * cosmo.a;
    for (p, v) in pl.pos.iter().zip(&pl.vel) {
        pos.push([p[0] as f32, p[1] as f32, p[2] as f32]);
        // peculiar velocity such that v_pec + H a x = internal velocity
        vel.push([(v[0] - ha * p[0]) as f32, (v[1] - ha * p[1]) as f32, (v[2] - ha * p[2]) as f32]);
    }
    // hot uniform background inside r < 1 (mean density of a 32^3-in-(4 Mpc/h)^3 box)
    let n_bg = (512.0 * 4.0 / 3.0 * std::f64::consts::PI) as usize;
    for _ in 0..n_bg {
        let u = rng.unit_vector();
        let r = rng.uniform().cbrt();
        pos.push([(r * u[0]) as f32, (r * u[1]) as f32, (r * u[2]) as f32]);
        vel.push([(3000.0 * rng.normal()) as f32, (3000.0 * rng.normal()) as f32, (3000.0 * rng.normal()) as f32]);
    }
    // cold shell at r = 3 at rest in comoving coordinates (peculiar velocity 0)
    let n_shell = 50;
    for _ in 0..n_shell {
        let u = rng.unit_vector();
        pos.push([(3.0 * u[0]) as f32, (3.0 * u[1]) as f32, (3.0 * u[2]) as f32]);
        vel.push([0.0; 3]);
    }
    let set: Vec<u32> = (0..pos.len() as u32).collect();
    let params = Params::default();
    let s = subfind::unbind(set.clone(), &pos, &vel, &cosmo, &params).expect("bound");
    let n_pl = s.members.iter().filter(|&&i| (i as usize) < n_p).count();
    let n_bgb = s.members.iter().filter(|&&i| (i as usize) >= n_p && (i as usize) < n_p + n_bg).count();
    let n_sh = s.members.iter().filter(|&&i| (i as usize) >= n_p + n_bg).count();
    eprintln!("bound: plummer {n_pl}/{n_p}, background {n_bgb}/{n_bg}, shell {n_sh}/{n_shell}");
    assert!(n_pl as f64 >= 0.97 * n_p as f64, "Plummer bound {n_pl}");
    assert!(n_bgb as f64 <= 0.01 * n_p as f64, "background bound {n_bgb}");
    assert_eq!(n_sh, 0, "Hubble flow must unbind the comoving shell");
    let rel = (s.members.len() as f64 - n_p as f64) / n_p as f64;
    assert!(rel.abs() < 0.03, "bound mass off by {rel}");
    // without the Hubble term the cold shell is bound (Phi < 0, no kinetic energy)
    let mut p2 = params.clone();
    p2.hubble_flow = false;
    let s2 = subfind::unbind(set, &pos, &vel, &cosmo, &p2).expect("bound");
    let n_sh2 = s2.members.iter().filter(|&&i| (i as usize) >= n_p + n_bg).count();
    assert!(n_sh2 >= 45, "shell bound without Hubble flow: {n_sh2}");
}

/// Host Plummer sphere with one compact satellite: the full pipeline (FoF -> SUBFIND) must
/// return exactly two well-resolved subhaloes with the right masses and positions.
#[test]
fn two_subhalo_halo() {
    let mut rng = Rng::new(5);
    let mp = 1e9;
    let host = plummer(20000, 2e13, 0.15, 1.5, &mut rng);
    let sat = plummer(2000, 2e12, 0.02, 0.2, &mut rng);
    let mut b = Builder::new(6.0, 1.0, mp, 0.003);
    let ch = [3.0, 3.0, 3.0];
    let cs = [3.25, 3.0, 3.0];
    b.add(&host, ch, [0.0; 3], true);
    b.add(&sat, cs, [0.0, 400.0, 0.0], true);
    let snap = b.finish(0.0, &mut rng);
    let cat = find_catalog(&snap, &Params::default());
    let big: Vec<&SubRecord> = cat.subs.iter().filter(|s| s.n_bound >= 100).collect();
    for s in &big {
        eprintln!("sub n={} central={} pos={:?}", s.n_bound, s.is_central, s.pos);
    }
    assert_eq!(big.len(), 2, "expected host + satellite");
    let (c, s) = (big[0], big[1]);
    assert!(c.is_central && !s.is_central && c.group == s.group);
    assert!((12000..=20500).contains(&c.n_bound), "host {}", c.n_bound);
    assert!((1600..=2050).contains(&s.n_bound), "satellite {}", s.n_bound);
    let d = |p: [f64; 3], q: [f64; 3]| ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt();
    assert!(d(c.pos, ch) < 0.03, "host centre {:?}", c.pos);
    assert!(d(s.pos, cs) < 0.01, "satellite centre {:?}", s.pos);
    assert!((s.vel[1] - 400.0).abs() < 40.0, "satellite bulk velocity {:?}", s.vel);
    // the satellite's tracers are satellite particles (IDs 20000..22000)
    assert!(s.tracers.iter().all(|&t| (20000..22000).contains(&t)));
    // inclusive mass of the group = central + satellite (+ any small ones)
    let g = &cat.groups[c.group as usize];
    let tot: u32 = cat.subs.iter().filter(|x| x.group == c.group).map(|x| x.n_bound).sum();
    assert_eq!(g.m_incl, tot);
    assert_eq!(g.m_excl_central, c.n_bound);
    // ID maps agree with the records
    for (k, sr) in cat.subs.iter().enumerate() {
        for &t in &sr.tracers {
            assert_eq!(cat.sub_of_id[t as usize], k as u32);
            assert_eq!(cat.group_of_id[t as usize], sr.group);
        }
    }
}

/// M200c of an NFW realisation about the potential minimum.
#[test]
fn nfw_m200c() {
    let mut rng = Rng::new(9);
    let mp = 1e9;
    let n200 = 50000usize;
    let cosmo = cosmo_a1(10.0, 1, mp, 0.002);
    let m200 = n200 as f64 * mp;
    let r200 = (3.0 * m200 / (4.0 * std::f64::consts::PI * 200.0 * cosmo.rho_crit())).cbrt();
    let halo = nfw(n200, 5.0, r200, 2.0, &mut rng);
    let mut b = Builder::new(10.0, 1.0, mp, 0.002);
    b.add(&halo, [4.0, 5.0, 6.0], [0.0; 3], true);
    let snap = b.finish(0.0, &mut rng);
    let cat = find_catalog(&snap, &Params::default());
    let g = &cat.groups[0];
    let rel_m = g.m200c as f64 / n200 as f64 - 1.0;
    let rel_r = g.r200c / r200 - 1.0;
    eprintln!("NFW: M200c {} (true {n200}, {rel_m:+.4}), R200c {:.4} (true {r200:.4}, {rel_r:+.4}), M200m {} R200m {:.3}, n_fof {}, central {}",
        g.m200c, g.r200c, g.m200m, g.r200m, g.n_fof, g.m_excl_central);
    assert!(rel_m.abs() < 0.03, "M200c off by {rel_m}");
    assert!(rel_r.abs() < 0.01, "R200c off by {rel_r}");
    // 200 x mean encloses more than 200 x critical
    assert!(g.m200m > g.m200c && g.r200m > g.r200c);
    let d = ((g.pos[0] - 4.0).powi(2) + (g.pos[1] - 5.0).powi(2) + (g.pos[2] - 6.0).powi(2)).sqrt();
    assert!(d < 0.02, "centre off by {d}");
}

/// Level-parallel candidate processing gives exactly the sequential smallest-first result.
#[test]
fn level_parallel_equals_sequential() {
    let mut rng = Rng::new(21);
    let mp = 1e9;
    let host = plummer(8000, 8e12, 0.1, 1.0, &mut rng);
    let s1 = plummer(800, 8e11, 0.015, 0.15, &mut rng);
    let s2 = plummer(500, 5e11, 0.012, 0.12, &mut rng);
    let mut b = Builder::new(1.0, 1.0, mp, 0.002);
    b.add(&host, [0.0; 3], [0.0; 3], true);
    b.add(&s1, [0.15, 0.0, 0.0], [0.0, 300.0, 0.0], true);
    b.add(&s2, [-0.1, 0.12, 0.0], [200.0, 0.0, 0.0], true);
    let pos: Vec<[f32; 3]> = b.pos.iter().map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect();
    let vel: Vec<[f32; 3]> = b.vel.iter().map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect();
    let cosmo = cosmo_a1(100.0, 1_000_000, mp, 0.002);
    let params = Params::default();
    let par = subfind::find_in_group(&pos, &vel, &cosmo, &params);
    // sequential reference
    let tree = kdtree::KdTree::build(&pos);
    let (rho, ngb) = subfind::densities(&tree, &pos, params.k_dens, params.n_ngb);
    let mut cands = subfind::candidates(&rho, &ngb, params.n_ngb, params.n_min);
    cands.sort_by(|a, b| a.len().cmp(&b.len()).then(a[0].cmp(&b[0])));
    let mut claimed = vec![false; pos.len()];
    let mut seq = Vec::new();
    for c in cands {
        let set: Vec<u32> = c.into_iter().filter(|&i| !claimed[i as usize]).collect();
        if set.len() < params.n_min {
            continue;
        }
        if let Some(s) = subfind::unbind(set, &pos, &vel, &cosmo, &params) {
            for &i in &s.members {
                claimed[i as usize] = true;
            }
            seq.push(s);
        }
    }
    seq.sort_by(|a, b| b.members.len().cmp(&a.members.len()).then(a.members[0].cmp(&b.members[0])));
    assert_eq!(par.len(), seq.len());
    for (x, y) in par.iter().zip(&seq) {
        assert_eq!(x.members, y.members);
    }
    assert!(par.len() >= 3 && par[1].members.len() > 600 && par[2].members.len() > 350, "{:?}",
        par.iter().map(|s| s.members.len()).collect::<Vec<_>>());
}

/// Streaming end to end on a synthetic series with shuffled particle order in every file:
/// catalogues written, snapshots deleted except a = 0.5 and 1.0, trees link the same objects
/// by particle ID, the infalling satellite merges into the host and M_peak is recorded.
#[test]
fn stream_and_id_matching() {
    let snapdir = tmpdir("stream_snaps");
    let out = tmpdir("stream_out");
    synth::write_series(&snapdir, 3).unwrap();
    // dense maps kept, so that the trees can be rebuilt in memory below
    let opts = stream::StreamOpts { poll_s: 0.05, idle_timeout_s: 5.0, lean_maps: false, ..Default::default() };
    let summary = stream::watch_run(&snapdir, &out, &Params::default(), &opts).unwrap();
    eprintln!("{summary}");
    for (a, kept) in [("0.2500", false), ("0.5000", true), ("0.7500", false), ("1.0000", true)] {
        assert_eq!(snapdir.join(format!("snap_a{a}.bin")).exists(), kept, "a = {a}");
        assert!(out.join("catalogs").join(format!("cat_a{a}.json")).exists());
    }
    assert!(out.join("FINDER_DONE.json").exists() && out.join("tree.csv").exists() && out.join("branches.csv").exists());
    // the stream log has one row per snapshot
    let log = std::fs::read_to_string(out.join("stream_log.csv")).unwrap();
    assert_eq!(log.lines().count(), 5);
    // rebuild in memory and check the links by particle ID
    let cats = output::list_catalogs(&out);
    let mut linker = tree::Linker::new();
    let mut stored = Vec::new();
    for (_, t) in &cats {
        let c = output::read_catalog(&out, t).unwrap();
        linker.add(&c);
        stored.push(c);
    }
    linker.finish();
    let forest = linker.forest();
    let br = tree::branches(&linker, &forest);
    // identify objects by the ID ranges of their tracers: host 0..6000, sat 6000..7500, iso 7500..10000
    let who = |tr: &[u32]| -> usize {
        let mut c = [0usize; 3];
        for &t in tr {
            if t < 6000 {
                c[0] += 1
            } else if t < 7500 {
                c[1] += 1
            } else if t < 10000 {
                c[2] += 1
            }
        }
        (0..3).max_by_key(|&k| c[k]).unwrap()
    };
    // identify each branch by the tracers of its member in the first snapshot
    let first_who = |b: &tree::Branch| -> Option<usize> {
        (0..linker.snaps[0].len()).find(|&i| forest.bend[0][i] == b.end).map(|i| who(&linker.snaps[0].tracers[i]))
    };
    // the isolated clump and the host are single surviving branches spanning all 4 snapshots
    for obj in [0usize, 2] {
        let b: Vec<&tree::Branch> = br.iter().filter(|b| b.surviving && b.n_last > 1000 && first_who(b) == Some(obj)).collect();
        assert_eq!(b.len(), 1, "object {obj}");
        assert_eq!(b[0].length, 4, "object {obj} branch length");
        assert!(b[0].infall_snap.is_none());
        assert_eq!(b[0].mpeak_excl_pre, b[0].mpeak_excl);
        assert!(b[0].mpeak_fof_pre >= b[0].mpeak_excl_pre && b[0].mpeak_m200c_pre > 0);
    }
    // the satellite: one branch starting with satellite tracers, peak bound mass ~1500, which
    // does not survive (merged into the host at a = 1) and whose remnant ends in the host group
    let sb: Vec<&tree::Branch> = br.iter().filter(|b| b.mpeak_excl > 1000 && first_who(b) == Some(1)).collect();
    assert_eq!(sb.len(), 1, "satellite branches: {}", sb.len());
    let s = sb[0];
    eprintln!("satellite branch: {s:?}");
    assert!(!s.surviving && s.first_snap == 0 && s.mpeak_excl >= 1300 && s.mpeak_excl <= 1500);
    // at a = 0.25 the satellite is its own FoF group (d = 1.2 Mpc/h): pre-infall M_peak exists
    assert!(s.mpeak_fof_pre >= s.mpeak_excl_pre && s.mpeak_excl_pre >= 1200);
    assert!(s.mpeak_incl_pre >= s.mpeak_excl_pre);
    let host_last = stored[3].group[stored[3].group.iter().zip(&stored[3].is_central).position(|(_, &c)| c).unwrap()];
    assert_eq!(s.host_at_last, Some(host_last), "satellite remnant must end in the host's group");
}

#[test]
fn watch_root_only_touches_opted_in_runs() {
    let root = tmpdir("optin_root");
    let out = tmpdir("optin_out");
    synth::write_series(&root.join("g_test"), 3).unwrap();
    synth::write_series(&root.join("cdm"), 3).unwrap();
    let opts = stream::StreamOpts { poll_s: 0.05, idle_timeout_s: 5.0, ..Default::default() };
    stream::watch_root(&root, &out, &Params::default(), &opts, 1, &["cdm*".to_string(), "wdm*".to_string()]).unwrap();
    assert!(root.join("g_test").join("snap_a0.2500.bin").exists(), "non-opted-in run must be untouched");
    assert!(!out.join("g_test").exists());
    assert!(!root.join("cdm").join("snap_a0.2500.bin").exists());
    assert!(out.join("cdm").join("finder").join("FINDER_DONE.json").exists());
    assert!(stream::opted_in(&root, "WDM1000", &["wdm*".into()]) && !stream::opted_in(&root, "g_dl", &["wdm*".into()]));
}

/// Lean maps (v5): the sparse link maps give byte-identical trees to the dense v4 maps, the
/// intermediate maps are pruned after the trees are built, and the final dense map is kept.
#[test]
fn lean_maps_identical_trees() {
    let mut trees = Vec::new();
    for lean in [false, true] {
        let snapdir = tmpdir(if lean { "lean_snaps_l" } else { "lean_snaps_d" });
        let out = tmpdir(if lean { "lean_out_l" } else { "lean_out_d" });
        synth::write_series(&snapdir, 3).unwrap();
        let opts = stream::StreamOpts { poll_s: 0.05, idle_timeout_s: 5.0, lean_maps: lean, ..Default::default() };
        stream::watch_run(&snapdir, &out, &Params::default(), &opts).unwrap();
        let cd = out.join("catalogs");
        for a in ["0.2500", "0.5000", "0.7500"] {
            assert_eq!(cd.join(format!("maps_a{a}.bin")).exists(), !lean, "a = {a}");
        }
        let fin = std::fs::read(cd.join("maps_a1.0000.bin")).unwrap();
        assert_eq!(&fin[0..8], b"S3DMAPS1", "final map must stay dense");
        trees.push((std::fs::read(out.join("tree.csv")).unwrap(), std::fs::read(out.join("branches.csv")).unwrap(), std::fs::read(out.join("branch_tracers.bin")).unwrap()));
    }
    assert!(trees[0] == trees[1], "lean and dense maps must give identical trees");
    // a rebuild from link maps is checked against the catalogue order
    let snapdir = tmpdir("lean_snaps_r");
    let out = tmpdir("lean_out_r");
    synth::write_series(&snapdir, 3).unwrap();
    let opts = stream::StreamOpts { poll_s: 0.05, idle_timeout_s: 5.0, lean_maps: true, max_snaps: 3, ..Default::default() };
    stream::watch_run(&snapdir, &out, &Params::default(), &opts).unwrap();
    let m = std::fs::read(out.join("catalogs").join("maps_a0.7500.bin")).unwrap();
    assert_eq!(&m[0..8], b"S3DMAPS2");
    assert!(m.len() < 16 + 8 * 10000, "link map must be smaller than a dense one");
    std::fs::remove_file(out.join("catalogs").join("cat_a0.5000.json")).unwrap();
    assert!(tree::build_trees(&out, Params::default().n_tracers).is_err(), "inconsistent link map must be detected");
}
