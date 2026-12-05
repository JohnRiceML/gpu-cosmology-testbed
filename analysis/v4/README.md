# v4 analysis: mass definitions, quantiles, universality, fragmentation, seeds

Analysis demanded by the referee panel for version 4 of the 2D WDM mass-definition paper.
Python 3 with numpy only (no scipy, no pytest). Read-only on the run directories.

## Run

One command regenerates every table and figure of the v4 results from the run directories:

    python analysis/v4/run_v4.py --seed 20261129

Defaults: `--exp D:\cosmo-runs\experiments\exp-v4`, `--seeds D:\cosmo-runs\experiments\exp-v4-seeds`,
`--conv D:\cosmo-runs\experiments\conv-20261021`, output to `<exp>\analysis_v4`.
`--seed` seeds every bootstrap; point estimates do not depend on it.
Other options: `--out`, `--n-boot` (1000), `--n-boot-fit` (100), `--legacy NAME=DIR` (analyse a
further experiment directory, e.g. the v3 data), `--skip main,seeds,conv`, `--no-flags` (do not
require `COMPLETE` and `PRUNED.txt`), `--cache`.

Print the headline tables of a finished run (reads the JSON, computes nothing):

    python analysis/v4/summarize_v4.py D:\cosmo-runs\experiments\exp-v4\analysis_v4\results_v4.json

Tests:

    python -m unittest discover -s analysis/v4/tests -v

`test_regression_v3.py` needs the seed-1 catalogues (`V4_TEST_EXP`, default
`D:\cosmo-runs\experiments\exp-corrected`) and is skipped without them.

## Inputs

Per model directory: `meta.json`, `subhalos\hosts_a1.000.csv`, `branches_a1.000.csv`,
`subhalos_a*.csv` (all snapshots), `subhalos_a*_extra.csv` (tracer IDs), `tree.csv`.
`snap_a1.000.bin` is not needed. Models are found through `meta.json` (`dm.model`,
`dm.M_hm_particles`), not through directory names. A suite directory holds one CDM run and its
WDM runs; the seeds directory holds one such suite per `seed<N>` subdirectory.

## Outputs

- `results_v4.json`: everything, including a `headline` block and `meta` (config, inputs, definitions).
- `figures_v4.json`: small-series figures in the format of `paper/v3/figures_v3.json`.
- CSV tables: `curves`, `quantiles`, `fits`, `joint_fits`, `universality`, `per_object`, `window`,
  `mu_binned`, `matched_central_budget`, `upturn`, `dn_dlnm`, `seed_scatter`, `convergence`, `refs3d`.
- `cache\*.npz`: parsed catalogues (safe to delete).

## Definitions

Masses are in particle masses of each run; x = M/M_hm; R/R_hm = (M/M_hm)^(1/2).

| Sample | Objects | Bootstrap unit |
|---|---|---|
| `field` | every FoF group of the box | one of 10 x 10 box patches (CDM and WDM share phases, so a patch is a matched pair of sub-volumes) |
| `sub_all` | surviving subhaloes inside R_host of all paired groups with CDM n_fof >= 1000 | (CDM group, WDM group) pair |
| `sub_gt30` | the same, groups with CDM M_host > 30 M_hm | pair |
| `sub_top30` | the same, the 30 most massive CDM groups | pair |

| Definition | Field groups | Subhaloes |
|---|---|---|
| `excl` | SUBFIND exclusive bound mass of the central at a = 1 | exclusive M_peak (the old way) |
| `fof` | FoF particle number | not defined |
| `incl` | bound mass of the central plus all satellites of the group at a = 1 | inclusive M_peak (below) |
| `*_partner` | WDM group counted at the mass of its central-to-central matched CDM group | WDM subhalo counted at the M_peak of its tracer-matched CDM branch |
| `*_hostnorm` | – | own-mass counts, ratio divided by sum(M_host,WDM)/sum(M_host,CDM) |

Unmatched objects keep their own mass in the `*_partner` recounts.
`mu_binned.csv` gives ratios in bins of mu = m/M_host instead.

**Inclusive peak mass** (`v4lib/inclusive.py`). The catalogues hold every snapshot's subhaloes
with `host_id` and `is_central`, and `tree.csv` links them. At each snapshot the inclusive mass
of a central is the summed bound mass of all subhaloes of its FoF group; a satellite's inclusive
mass is its own bound mass (the finder has one level of hierarchy). The inclusive peak is the
maximum along the main branch over the snapshots before the branch is first a satellite, and
never less than the exclusive M_peak. The pre-infall restriction stops a satellite that is
briefly relabelled "central" from inheriting its host's mass. The branch walk reproduces the
catalogue `m_peak` exactly (checked in the loader tests). This is a proxy: it is not a
spherical-overdensity or FoF mass at peak, because per-snapshot FoF masses are not stored.

**Matching** (`v4lib/matching.py`), as in `review/excess/excess_match.py`: most shared
most-bound tracer IDs (at least 2), else nearest Lagrangian centroid within 0.5 R_L and a factor
3 in M_peak; surviving branches are tried before disrupted ones. Groups are paired by a
mass-weighted vote of their matched subhaloes, then by position; where
`analysis\pairing.csv` of cosmo-analysis exists the agreement is recorded
(`pairing.check_vs_cosmo_analysis_pairing_csv`).

**Quantiles** (`v4lib/stats.py`). M20, M50, M80 are where the weighted isotonic (PAVA) fit to the
binned WDM/CDM ratio crosses 0.2, 0.5, 0.8, by log-linear interpolation between bin centres.
Bins are 0.15 dex in M/M_hm with edges at integer multiples of 0.15 dex, so all models share
them, and start at the completeness limit (160 particles of the run). Status `below` means the
ratio already exceeds the level in the first bin (the quantile lies below completeness); `above`
means it is never reached. Intervals are 16–84 % (and 2.5–97.5 %) of the pair bootstrap. The
interpolation itself is accurate to about 3 % for the curves met here (tested).

**Parametric fit**: f = [1 + (alpha/x)^beta]^(-s/beta) in the parameters (M50, s, beta), with
s = beta |gamma| the low-mass slope and beta the knee sharpness (bounded to 0.3–60; a one-sided
95 % lower bound is reported). Conditional-binomial likelihood as in `wdm.rs`.

**Universality**: chi-square of the difference between adjacent models in shared M/M_hm bins
(N_cdm >= 20 in both, above both completeness limits), summed over pairs, plus a chi-square
about the inverse-variance mean of all models. Reported for M <= 10 M_hm and M <= 30 M_hm.

**Fragmentation upturn**: field-group dn/dlnM in 0.1-dex bins from 20 particles; the minimum
below M_hm is located in the WDM/CDM ratio and in the WDM dn/dlnM, in FoF mass and in central
bound mass. The transcription M_lim = 4.09/(d k_peak) particles predicts slope −1 against k_peak
and a factor 2 in mass between 3072² and 6144².

**Convergence**: same-seed variants are compared with a paired patch bootstrap (identical patch
multiplicities in both runs); the second seed uses independent errors.

## Layout

    run_v4.py            command-line driver
    summarize_v4.py      print headline tables from results_v4.json
    v4lib/io.py          catalogue loader and cache
    v4lib/inclusive.py   branches and inclusive peak mass
    v4lib/matching.py    tracer matching
    v4lib/stats.py       isotonic quantiles, bootstrap, fit, chi-square
    v4lib/core.py        one WDM model against CDM: samples, curves, quantiles, shifts, upturn
    v4lib/experiment.py  suites: universality, joint fit, seeds, convergence
    v4lib/refs3d.py      3D reference forms
    v4lib/outputs.py     CSV tables, headline, figures
    tests/               unit tests (synthetic catalogues with known answers) and a v3 regression
