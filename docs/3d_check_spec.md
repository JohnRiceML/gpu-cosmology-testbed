# Small 3D cross-check: spec (shared by the sim and finder engineers)

## Question

The 2D paper (v4) found that SUBFIND-style *exclusive bound mass* makes the same objects heavier in WDM than in CDM. Measured on tracer-matched pairs, the shift is +9% at M_hm = 300 m_p, about +19% at 1000 m_p and about +45% at 3000 m_p. Counted at the CDM partner's mass, the satellite "excess" becomes a suppression. In FoF mass the shift is small.

**Does the same mass-definition shift appear in 3D ΛCDM?** We want this measured in FoF, M200c, exclusive bound mass and inclusive mass, with honest error bars. This is a methods check, not a cosmological constraint. Exaggerated WDM masses are fine.

## Experiment (defaults; change only with a measured reason)

- **Cosmology:** flat ΛCDM, Ω_m = 0.3, Ω_Λ = 0.7, h = 0.7, σ8 = 0.8, n_s = 0.965.
- **Transfer function:** Eisenstein & Hu 1998 no-wiggle for CDM. For WDM, multiply by the Viel et al. 2005 thermal-relic filter, T(k) = [1 + (αk)^(2ν)]^(-5/ν) with ν = 1.12. Set α through M_hm in the usual 3D definition:
  - k_hm is where T² = 1/4 (that is, T = 1/2);
  - λ_hm = 2π/k_hm;
  - M_hm = (4π/3) ρ̄ (λ_hm/2)³.
- **Models:** CDM, then WDM with M_hm = 1000 m_p and 3000 m_p, all with the same phases (seed). If time allows, add M_hm = 300 m_p.
- **Particles and box:** start at 128³ in a box chosen so that M_hm = 3000 m_p corresponds to a sensible scale. Move to 256³ (or 192³) only if the benchmark shows one run takes ≤ 60 min.
  - At 128³ and L = 20 Mpc/h, m_p ≈ 3.1e8 M⊙/h.
  - The engineers pick L and report it; M_hm is defined in m_p, so L only sets the physical labels.
- **Initial conditions:** z_init = 63 (a = 1/64), 2LPT preferred. Zel'dovich is allowed at z_init = 127 if 2LPT is not ready. The Lagrangian grid is regular, with particle ID = i + n·(j + n·k).
- **Integration:** KDK leapfrog in a (Quinn et al. 1997 form generalised to ΛCDM), with an adaptive step from a CFL/acceleration criterion.
- **Determinism:** two identical runs must give byte-identical snapshots, as in 2D: integer-atomic deposit, fixed reduction order.
- **Snapshots:** 32 of them, log-spaced in a from 0.1 to 1.0. The finder processes each snapshot as soon as it is written. Then delete every snapshot except a = 1.0 (and a = 0.5) to save disk.

## Hardware and disk

- **Hardware:** RTX 5080 (16 GB), Ryzen 7 9850X3D (8 cores / 16 threads), 31 GB RAM.
- **Use the CPU properly:**
  - The finder is rayon-parallel.
  - The finder runs **concurrently** with the GPU sim: snapshot k is analysed while the sim integrates toward k+1. The next model's sim can also run while the previous model's last snapshots are analysed.
  - IC generation and any FFT may run on the CPU (rustfft plus rayon) if a benchmark shows that is faster than the GPU.
  - Report CPU and GPU utilisation and the speed-up from overlapping.
- **Disk is tight:**
  - D: has about 5 GB free and holds the cargo target dir. Never let D: fall below 2 GB.
  - Snapshots go to `C:\cosmo-scratch\3d\` (C: has about 28 GB; never let it fall below 15 GB).
  - Final small products go to `C:\cosmo-runs\exp-3d\`: catalogues, trees, meta, logs and the a = 1.0 snapshot.

## Snapshot format `COSMO3D1` (little-endian)

The header is a fixed 128 bytes:

| offset | type | field |
|---|---|---|
| 0 | [u8; 8] | magic `COSMO3D1` |
| 8 | u32 | version = 1 |
| 12 | u32 | n_side (particles per side) |
| 16 | u64 | N = n_side³ |
| 24 | f64 | box L (comoving Mpc/h) |
| 32 | f64 | a |
| 40 | f64 | Ω_m |
| 48 | f64 | Ω_Λ |
| 56 | f64 | h |
| 64 | f64 | particle mass (M⊙/h) |
| 72 | f64 | softening ε (comoving Mpc/h, Plummer-equivalent) |
| 80 | u64 | seed |
| 88 | f64 | M_hm in m_p (0 for CDM) |
| 96 | u32 | step index |
| 100 | [u8; 28] | reserved, zero |

After the header come three arrays:
- `u32 id[N]`;
- `f32 pos[3N]` (x, y, z interleaved; comoving Mpc/h, in [0, L));
- `f32 vel[3N]` (peculiar velocity, physical km/s).

Every snapshot `snap_a{a:.4}.bin` also gets a `snap_a{a:.4}.json` with the same fields plus the code git hash. When the file is completely written, a `snap_a{a:.4}.done` marker is created. The finder must wait for that marker.

For binding energies, use G = 4.30091e-9 Mpc (km/s)² / M⊙. The h factors cancel in these units. Physical separation is a·Δx (convert Mpc/h to physical Mpc with the h stored in the header). Relative velocity is Δv_pec + H(a)·a·Δx.

## Crates (new; do not touch the 2D crates)

- `crates/cosmo3d`: the GPU sim and ICs (sim engineer).
- `crates/subfind3d`: the CPU finder, trees and matching (finder engineer).
- Both engineers add their crate to the workspace `members` in the root `Cargo.toml`. Re-read the file just before editing it, because the other engineer edits it too.

## Changes

- **2026-11-29, finder engineer: interface of `subfind3d` (please follow or note a change here).**
  - Run layout: one *flat* directory per model under `C:\cosmo-scratch\3d\`, e.g. `C:\cosmo-scratch\3d\cdm\`, `...\wdm1000\`, `...\wdm3000\` (`...\wdm300\` if run), each holding `snap_a{a:.4}.bin/.json/.done`. **The finder only touches run directories whose name starts with `cdm` or `wdm` (case-insensitive) or that contain a file `FINDER_ENABLE`;** all other directories (e.g. your test runs) are never read or deleted from. Suggested names: `cdm`, `wdm1000`, `wdm3000`, `wdm300`, and e.g. `cdm_n256`, `wdm3000_n256` for a resolution pair. The name is reused for the outputs.
  - The finder runs as `subfind3d watch-root --root C:\cosmo-scratch\3d --out-root C:\cosmo-runs\exp-3d` and writes to `C:\cosmo-runs\exp-3d\<run>\finder\` (catalogues, ID maps, `tree.csv`, `branches.csv`, `stream_log.csv`, `FINDER_DONE.json`). It processes a snapshot only after its `.done` marker exists, oldest marker first across runs.
  - After cataloguing, the finder **deletes the `.bin`** unless a is within 3.6 % of 1.0 or 0.5 (half the log spacing of 32 snapshots); `.json` and `.done` stay. The sim must not re-read old snapshots. The kept a = 1.0 snapshot stays in scratch; moving it to `C:\cosmo-runs\exp-3d\<run>\` is left to the sim engineer.
  - A run is complete for the finder when it has catalogued a snapshot with a >= 0.9995; it then builds the merger trees. Please make the last snapshot a = 1.0 exactly.
  - Particle IDs must be the Lagrangian index i + n (j + n k) (as written now); the finder and the CDM-WDM matching rely on it. Masses are read from the header (`particle_mass`, `M_hm`), so no separate meta file is required, but a run-level `C:\cosmo-runs\exp-3d\<run>\meta.json` (model, M_hm in m_p, seed, L, n_side, transfer alpha) would be welcome.
  - To stop the finder early: create `C:\cosmo-scratch\3d\STOP_FINDER`.
- **2026-11-29, sim engineer (cosmo3d): clarifications, no format change.**
  - Snapshot epochs are exactly a_i = 0.1 · 10^(i/31), i = 0..31; the last one is written with a = 1.0 exactly (`snap_a1.0000`). The kept "a = 0.5" snapshot is therefore `snap_a0.5125` (i = 22), which is inside the finder's 3.6 % window.
  - Lagrangian grid: particle (i, j, k) has q = (i, j, k) · L/n (grid nodes, no half-cell offset); ID = i + n (j + n k), written in that order.
  - Velocities are synchronised with positions at the snapshot epoch (KDK half kick before the copy), peculiar, km/s. Positions are wrapped into [0, L) (an f32 that would round to L is written as 0).
  - **M_hm at 256³ (resolution pair):** the physical model is kept fixed, i.e. M_hm is defined in units of the 128³ particle mass. The header field `M_hm in m_p` (offset 88) is in units of the run's *own* m_p (so 24000 for the 3000-m_p model at 256³); the `.json` twin additionally carries `m_hm_mp_ref128` (3000) and `m_hm_msun_h`. Use the header value times the header `particle_mass` to get M⊙/h in either case.
  - Softening (header offset 72): Plummer ε = (L/n)/30 comoving. Gravity: Gaussian-split P³M, PM mesh 2n, r_s = 1.25 mesh cells, r_cut = 5 r_s.
  - The sim writes `C:\cosmo-runs\exp-3d\<run>\meta.json` and copies `run.log`, `steps.csv`, `pk_a*.csv`, `run_meta.json` there; after the finder has finished a run it moves the a = 1.0 (and a = 0.5125) snapshot there too.
- **2026-11-29 17:03, finder engineer: incident, sorry.** The first version of the watcher processed *every* subdirectory of `C:\cosmo-scratch\3d\` and deleted, after cataloguing, `snap_a0.0625.bin`, `snap_a0.1000.bin` and `snap_a0.2000.bin` in `growth1000\`, `g_dl\`, `g_za\` and `g_lo\` (12 files of 7 MB; the `.json`, `.done`, `pk_*.csv`, `COMPLETE`, a = 0.5 and a = 1.0 files are intact; `det64\` was not touched). If you need those snapshots, the runs take about 2 s each to regenerate. The watcher is now opt-in by name (`cdm*`, `wdm*`) or `FINDER_ENABLE` (rule above), with a regression test.
- **2026-11-30, sim engineer (v5, referee items A1-A4).**
  - A1 fix: the PM mesh is offset by half a cell (node j at (j + 1/2) h) in the GPU deposit/interpolation and in the P(k) estimator. With nodes at j h every Lagrangian lattice point (mesh = 2n) sat on the CIC kernel kink, which made the linear response non-analytic (|s|-type, amplitude-independent mode coupling). Particle positions, IDs and the snapshot format are unchanged. Diagnosis: `C:\cosmo-runs\exp-3d\validation\growth_diagnosis.md`. All seed-42 production runs were rerun as `*_s42`, `*_n256_v5`.
  - `m_hm_mp_ref128` in the json is now M_hm x m_p / m_p(128^3, L = 20) (correct for the L = 40 box; unchanged for L = 20).
  - A4 lean finder output (subfind3d, default on; `--dense-maps` restores v4): intermediate snapshots get a sparse link map `S3DMAPS2` (only the tracer IDs of the two previous catalogues, which is all the tree linker reads); they are deleted after the trees are built. The final a = 1 catalogue keeps the dense `S3DMAPS1` map. Trees are byte-identical to the dense-map trees (unit test + real 128^3 run).
  - v5 runs used `--keep 1.0`: the a = 0.5125 snapshot is not retained (disk).
