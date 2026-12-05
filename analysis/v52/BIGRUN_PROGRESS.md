# Big-run progress log (paper v5.2)

Internal record of the 256^3/L20 five-seed suite and the 384^3/L40 run: what ran, what was found, where
everything lives. Newest entries at the bottom of each section.

## Team and roles

| Who | Role | Writes to |
|---|---|---|
| Main Claude session | coordination, site #bigrun block, make_bigrun_json.py, this log | site/js/bigrun.js, #bigrun in site/index.html, site/assets/bigrun_v52.json, site/tools/make_bigrun_json.py |
| Engineer subagent (Claude) | cosmo3d_384 code, pipelines | D:\cosmo-build\, C:\cosmo-runs\exp-3d\bin\v5\, analysis/v52/pipeline_n*.py, n384_L40.py |
| Twins session (Claude) | paper_v52.md, audit, paper.html, rest of site | paper only on approvals given in its own chat |
| Neon panel (Gemini via Antigravity `agy`, gemini-4-neon-xhigh / gemini-4-hydrogen-xhigh) | independent read-only review and drafting on copies | D:\cargo-target\tmp\paper\v5\gemini_*\ only |
| User | launches long GPU jobs (validate, run), approves commits | - |

## 256^3/L20 five-seed suite

Driver `analysis/v52/pipeline_n256_seeds.py`, analyses `analysis/v52/n256_seeds.py`, outputs
`C:\cosmo-runs\analysis_v52\n256_seeds\` (pipeline.log, pair_*, halos_*, nmin_*, sats_*, seed*_summary.json,
n256_seeds_v52.json). Per seed: CDM, WDM M_hm 3000, WDM M_hm 300 (physical units of the 128^3 runs), same
seed as 128^3 so the same haloes; native finder-depth reruns at depth 15 and 5.

| Seed | M_hm 3000 pairs, median / mean | depth 15 median | M_hm 300 pairs, median / mean | depth 15 median | done |
|---|---|---|---|---|---|
| 42 | 25, 1.0660 / 1.0885 (paper's existing run) | 1.0298 | not run | - | earlier |
| 44 | 22, 1.0817 / 1.0845 | 1.0297 | 166, 1.0286 / 1.0614 | 1.0017 | 2026-12-03 |
| 45 | 19, 1.0722 / 1.1177 | 1.0114 | 175, 1.0217 / 1.0534 | 1.0008 | 2026-12-03 17:11 |
| 43 | 18, 1.0742 / 1.0932 | 1.0237 | 173, 1.0296 / 1.0594 | 1.0011 | 2026-12-03 20:10 |
| 46 | 22, 1.0531 / 1.0745 | 1.0027 | 127, 1.0318 / 1.0618 | 1.0021 | 2026-12-04 00:46 |

Final pooled, all seeds (site builder, hierarchical bootstrap, 16-84%): M_hm 3000 (seeds 42-46) n 106, median
1.0702 [1.0618, 1.0772], mean 1.0907 [1.0780, 1.1032]; M_hm 300 (seeds 43-46) n 641, median 1.0273
[1.0248, 1.0315], mean 1.0588 [1.0528, 1.0645]. Pipeline's own pooled summary: n256_seeds_v52.json
(PIPELINE_DONE 2026-12-04 00:45:47).

Finding so far: on the same haloes the 256^3 ratio is larger than at 128^3 because the native finder is 8x
deeper at fixed physical M_hm; at matched depth 15 it falls to ~1.00-1.03 and at depth 5 to ~1.00. Neon physics
review: depth explains ~75% of the 128->256 jump at M_hm 3000 but only 33-52% at M_hm 300; other contributors
(one-way matching, FoF bridging, subhalo survival, linking length). Satellites: too few ID-matched pairs at
256^3 (5-14 per seed) to conclude; 20-most-bound-ID matching is too strict.

Incidents: disk pauses (fixed by moving n_min output and scratch to D:); seeds 43, 44, 45 and 46 raw particles deleted
not archived (only seed 42 keeps full 256^3 data) (archive code only active after a pipeline restart that did not happen); GPU lock contention from
validate runs (~1.5 h total delay).

## 384^3/L40 run

Binary `C:\cosmo-runs\exp-3d\bin\v5\cosmo3d_384.exe` (shas in cosmo3d_384.sha256 beside it), source
`D:\cosmo-build\cosmo3d_384`, patch `D:\cosmo-build\cosmo3d_384.patch`. Driver `analysis/v52/pipeline_n384_L40.py`
(validate, run), analyses `n384_L40.py`, outputs `C:\cosmo-runs\analysis_v52\n384_L40\`, big files
`D:\cosmo-runs-384`.

The 384 lattice on the 512 PM mesh (ratio 4/3) creates a spurious CIC alias force with period 4 cells
(k_beat = 20.1 h/Mpc), which grew to 51000x in WDM P(k) at a = 0.1.

| Build | sha (short) | Remedy | Outcome |
|---|---|---|---|
| prebeat | b6bc1d43 | none | validated T0-T3, beat flagged by T4 |
| remedy A | 7a16955c | zero the 6 axial PM modes | Neon round 1: fails on displaced particles (sidebands). GPU validate 20:19 confirmed: beat 51267x unchanged. Retired |
| v3 | 9d3b27ab | 2-grid interlaced TSC, 1/1024 per-axis deposit | Neon round 2: deposit/interp mismatch gives self-force 3e-5 G m/h^2 (2500x CIC), breaks momentum. Confirmed in GPU unit test. Retired |
| v3b | d1c5d4f9 | interlaced TSC, 27-point deposit at 2^24 units, centre absorbs remainder | VALIDATE PASS 2026-12-04 00:59 (T0-T4). T1 byte identity at 128^3 32/32; T2 force rms 4.2e-4 (256 CIC 3.8e-3); bare-lattice 6.2e-4 G m/lat^2 (was 0.0304); beat/IC 5.6e-5; CDM IC caps 0.97; beatcheck axial fam/med 4.5 / 4.6 / 2.2 (WDM a 0.02/0.1/0.15) and 1.3 (CDM 0.1), was 549 / 51357 / 2411 / 375. Note: WDM IC PM caps 56 (ungated) - WDM IC has almost no physical power at k_beat so the ratio is ill-conditioned; evolved WDM beatcheck passes. |

Validate: `python pipeline_n384_L40.py validate` (analysis/v52, ~17-20 min GPU). Gates fail closed (T0 mesh,
T0b GPU vs f64 CPU model, T1 byte identity at 128^3, T2 force vs Ewald, T3 growth, T4 lattice/IC beat and
beatcheck). Then `python pipeline_n384_L40.py run` (~13-19 h + ~0.5 h for the second PM grid).

Neon reviews: `D:\cargo-target\tmp\paper\v5\gemini_384\r1_code.md`, `gemini_beat\b1_beat.md`,
`gemini_beat2\b2_tsc.md`.

## Log

- 2026-12-03 ~20:40: v3b installed; waiting for seed 46. Plan after seed 46: refresh site data; Neon final
  panel (numbers audit, physics review, draft paper section) in parallel; 384 validate then run; twins
  integrates the Neon-drafted section into paper_v52.md; polish site #bigrun.
- 2026-12-04 00:46: 256^3 suite complete (PIPELINE_DONE). Site data refreshed (5 seeds). Neon final panel
  launched in parallel: f1_numbers (hydrogen), f2_physics, f3_draft (neon), outputs in
  D:\cargo-target	mp\paper5\gemini_final\. User's overnight command runs 384 validate (v3b) then run.
- 2026-12-04 00:59: 384^3 validate PASSED with v3b; the user's chained command started the 384^3/L40 run (sim_cdm
  00:59:45). Neon f2_physics and f3_draft done (gemini_final); f1_numbers still running.
- 2026-12-04 01:03: Neon f1_numbers done. Applied: pooled summary regenerated (--pooled-only) with Table 6 fields,
  field_m200c_over_m200m and same_haloes_in_128_window (old file kept as n256_seeds_v52.pre_audit.json). Audit item 1
  (bootstrap nondeterminism) checked and rejected: combined_median is keyed and repeatable; the small interval
  differences come from group order. All three Neon reports sent to twins with framing notes (depth ~2/3 of the
  same-halo shift in 3D; M_hm 300 matched depth not converged at n_min 20; M200c/FoF -2% at M_hm 3000).
  Site #bigrun: depth-ladder chart, final-state copy aligned with the physics review.
- **2026-12-04 06:07** — 384³/L40 sim_cdm done: 4292 steps, 5.07 h wall, finder done, rc=0. sim_w3000 started 06:06 (--mhm 10125 own particles). Disk C 30.6 GB / D 97.8 GB (≈3 GB per sim). Remaining: w3000, w300, w1000 ≈ 15 h → expected done ≈ 21:00.
- **2026-12-04 10:25** — 384³ sim_w3000 done: 3685 steps, 4.29 h, finder done, rc=0. ana_w3000 started. Disk C 30.4 / D 95.7 GB. Remaining sims: w300, w1000 (~9–10 h) → expected done ≈ 20:00–21:00.
- **2026-12-04 10:36** — 384³/L40 ana_w3000 done (single seed, N_hm = 10125 particles at M_hm 3000).
  | depth (N_hm/n_min) | pairs | median | mean | cf. 256³/L20 (5 seeds) | cf. 128³ |
  |---|---|---|---|---|---|
  | ≈506 (n_min 20) | 140 | 1.0569 | 1.0861 | 1.070 / 1.091 (depth 1200) | 1.080 mean (depth 150) |
  | 15 (n_min 675) | 139 | 1.0032 | 1.0422 | 1.015 / 1.038 | 1.010 / 1.050 |
  | 5 (n_min 2025) | 140 | 1.0010 | 1.0256 | 1.002 / 1.017 | 1.026 mean |
  Aperture means: whole 1.0855, clip 0.5 1.0255, 1 1.0616, 1.5 1.0784, 2 1.0837. Same haloes vs 256³/L40 partner (132 in window): gmean 1.081 (384) vs 1.073 (256).
  Satellites: 0 ID-matched survivors at 384 → no satellite row from this run.
  Reading: matched-depth values agree with 128³ and 256³ within ~1%; the depth ladder holds in a 8× volume. sim_w300 started 10:36.
- **2026-12-04 20:34** — **384³/L40 PIPELINE_DONE.** w300 sim 4.85 h (4023 steps), w1000 sim 4.64 h (3900 steps); all rc=0. a=1 snapshots kept in D:\cosmo-runs-384 for AHF. Disk C 29.4 / D 91.4 GB.
  Native finder ladder (single seed 42; pooled cm with block bootstrap; means = geometric):
  | model (N_hm own) | depth 5 med/mean | depth 15 med/mean | full depth med/mean | pairs |
  |---|---|---|---|---|
  | M_hm 3000 (10125) | 1.001 / 1.026 | 1.003 / 1.042 | 1.057 / 1.086 (d 506) | 140 |
  | M_hm 1000 (3375) | 1.001 / 1.028 | 1.002 / 1.038 | 1.032 / 1.061 (d 169) | 371 |
  | M_hm 300 (1012.5) | 1.000 / 1.020 | 1.001 / 1.032 | 1.015 / 1.038 (d 51) | 1047 |
  Cross-resolution at depth 15 (mean): M3000 128³ 1.050 · 256³ 1.038 · 384³ 1.042; M300 128³ 1.034 · 256³ 1.041 · 384³ 1.032.
  Same haloes vs 256³/L40 partner (mean): M3000 1.073→1.081 (132), M1000 1.049→1.064 (355), M300 1.023→1.040 (967).
  M200c/FoF median: 0.894 / 0.892 / 0.901. Satellites ID-surviving-both: 0 / 16 / 92 (M300 retained bound median 0.741).
  Note: summary "depth15/depth5" (post-hoc thresholds on the n_min-20 catalogue) differ slightly from the native reruns (M3000 d15 median 1.007 vs 1.003); the site ladder uses the native reruns, like 128³ and 256³.
  Site: make_bigrun_json.py now emits ladder r384 + n384 block.
- **2026-12-04 ~21:30** — Site updated for 384: ladder gets a violet 384³ series (native reruns), header tag "complete · 5 seeds + 384³ big box", new lede paragraph, new "#br384" cards for M_hm 3000/1000/300 (native depth 15/5, same haloes 256³/L40 → 384³, M200c/FoF, satellites). Verified desktop + 375 px (no horizontal scroll). Backups of pre-384 files in %TEMP% (make_bigrun_json.pre384.py, bigrun.pre384.js, index.pre384.html).
  Neon 384 panel launched (D:\cargo-target\tmp\paper\v5\gemini_384\run_panel384.ps1): g1_numbers (hydrogen), g2_physics, g3_draft (§6.9).
- **2026-12-04 ~22:00** — Neon 384 panel done (gemini_384/g1_numbers.md, g2_physics.md, g3_draft.md = draft §6.9 + Tables 12–13). Applied site fixes from the audit: ladder n_min-20 rung now uses the pipeline's excl_over_fof interval (same as the cards); n384 depth15/depth5 carry depth + native flag. Corrections to the 20:34 entry (per audit): native pair counts differ by depth (M3000 d15 139; M1000 d15/d5 372/374; M300 d15/d5 1043/1040); M300 native depths are 14.89/4.99; same-halo n are n_with_pair (in-window 132/342/917); M1000 satellite retained-bound median 0.677. Neon g2 flagged: archived patch "stale" — false alarm (staged copy was the old 3 KB pre-beat patch; D:\cosmo-build\cosmo3d_384.patch is v3b, 71 KB). New physics points: L40 M300 incl/FoF mean 0.993 (−0.7%) in both L40 runs; a fixed-depth ν(M_hm) residual of ~1–2%/dex; one-way matching inflates same-halo shifts at M300/M1000.

## 2026-12-05 ~10:30 — site: big-box renders (visual upgrade, user request)
- New `site/tools/render_bigbox.py`: renders the kept 384³/L40 a=1 snapshots (D:\cosmo-runs-384) into `site/assets/bb/`: 10 h⁻¹Mpc slab through the full box for CDM and all three WDM models (2048 px plus 4096 px for zoom), shared colour scale log10(ρ/ρ̄) from −0.9 to 2.6; six 3 h⁻¹Mpc close-ups of matched M_hm 3000 pairs (CDM and WDM); `bigbox.json` with ring markers for every matched pair (from halos_<model>_n384L40.npz) and close-up metadata. Runs in about 1 min, CPU only. Visualisation only, no new statistics.
- Check: the geometric mean of `exp(lr_excl_over_fof)` over all 140 M3000 pairs = 1.086, matching the pipeline value.
- `site/index.html`: a hero render banner (auto-sweeping CDM|WDM divider) and, in #bigrun, "Inside the big box" (swipe/blink/zoom/pan explorer with pair rings, tooltips, slice KPIs, model switch) plus "Zoom on six twins" close-up cards. New `site/js/bigbox.js`.
- Verified on desktop and at 375 px (no horizontal scroll); no console errors from the new code.

## 2026-12-05 ~11:15: site, big-box 3D fly-through
- New `site/tools/export_bigbox3d.py` (about 30 s): a uniform random sample of 600k particle IDs from the 384³/L40 a=1 CDM and WDM M_hm 3000 snapshots, with per-particle log density from a 256³ CIC grid. Writes `site/assets/bb/p384a.bin` (220k particles, 3.1 MB; phones stop here) and `p384b.bin` (380k, 5.3 MB).
- New `site/js/bigbox3d.js`: a WebGL viewer with a cold↔warm morph by particle ID, rings for all 140 matched M3000 pairs, and an 8-step narrated fly-through into the most massive matched halo (camera keyframes, auto-exposure by distance).
- Check: the halo position frame matches the particle frame (187 sampled particles within 0.3 h⁻¹Mpc of the most massive CDM halo, against about 270 FoF members expected).
- Verified on desktop and at 375 px (no horizontal scroll); no console errors.

## 2026-12-05 ~12:30: site, four time-resolved big-box features (built by Neon, integrated and verified by Claude)
- Data: new `site/tools/export_bigbox_time.py` reads the 384³/L40 finder catalogs (32 snapshots, a = 0.1 to 1), tree.csv and the pk_a*.csv files. It writes `assets/bb/tl384.json` plus `tl384_{cdm,wdm3000}.bin` (subhaloes with ≥100 particles, linked to descendants; 5.8 MB and 0.3 MB), `depth384.json` (the six close-up pairs: groups and satellites), `tree384.json` (merger tree of the most massive matched pair: 1374 CDM nodes, 118 WDM) and `pk384.json`.
- Check: the simple post-hoc rule (satellites with n_bound < n_thr go back to the central) reproduces the pipeline's `dep_nthr_{50,100,200,500}` values and the production value exactly for all six pairs.
- Neon build panel at `D:\cargo-target\tmp\paper\v5\gemini_site\` (SPEC.md, run_build.ps1; roles b1_assembly neon, b2_finder hydrogen, b3_tree neon, b4_pk hydrogen; 5 to 11 min each). Its output had cp437 mojibake, repaired with an encode('cp437')/decode('utf-8') pass; the fixed copies are *.fixed.md and out/.
- New modules `js/assembly384.js`, `js/mergertree.js`, `js/finderdepth.js`, `js/pkgrowth.js` and sections #as-h, #mt-h, #fd-h, #pk-h in #bigrun. Claude's fixes: hid the per-satellite labels in the finder view and let the tree counter labels wrap. Backup of index.html before integration: $TEMP/index.pre_neon_time.html.
- Verified in the browser: the time-lapse plays, and its cosmic time matches t(a); the tree roots match the catalogue excl (53,870 / 51,291); the finder slider gives 1.1698 at n_thr 20 and 1.1496 at n_thr 500, both equal to the pipeline; the P(k) shot-noise line is right; the lede claims were checked against the data (WDM/CDM P at k≈4.4 is 0.008 at a=0.0156 and 0.886 at a=1). At 375 px there is no horizontal scroll, and there are no console errors.
