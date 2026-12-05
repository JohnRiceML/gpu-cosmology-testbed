#!/usr/bin/env python
r"""Markdown tables from universality_patches_basis.json (round 5, R4 M1.3). Prints to stdout."""
import json, sys

src = sys.argv[1] if len(sys.argv) > 1 else r"C:\cosmo-runs\analysis_v52\round5\universality_patches_basis.json"
J = json.load(open(src, encoding="utf-8"))


def fp(p):
    return "&le;0.001" if p <= 0.0011 else f"{p:.3f}"


print("### Reproduction of univ2d.json (10x10, before any change)\n")
print("| test | quantities compared | max relative difference | all bit-identical |")
print("|---|---|---|---|")
for k, t in J["tests"].items():
    r = t["reproduction"]
    print(f"| {k} | {len(r)} | {max(v['rel_diff'] for v in r.values()):.1e} | {all(v['exact'] for v in r.values())} "
          f"({', '.join(n for n, v in r.items() if not v['exact']) or '-'} not) |")

print("\n### Collapse test: T / dof, bootstrap p (null mean of T)\n")
print("| sample | def | x range | patches | dof | Helmert + diag (paper) | reversed Helmert + diag | block-rotated + diag: T med, p min/med/max (20) | "
      "full-rotated + diag: T med, p min/med/max (20) | LW scaled identity [inv] | proj. bin-diag target [inv] | bin-basis shrink, projected [inv] |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for k, t in J["tests"].items():
    s, d, x = k.split("|")
    for pl in ("10x10", "5x5"):
        v = t[pl]["variants"]
        one = lambda n: f"{v[n]['T']:.1f}, p={fp(v[n]['p_boot'])} ({v[n]['null_T_mean']:.0f}; &lambda;={v[n]['lam']:.2f})"
        rot = lambda n: f"{v[n]['T_median']:.1f}, {fp(v[n]['p_boot_min'])}/{fp(v[n]['p_boot_median'])}/{fp(v[n]['p_boot_max'])}"
        print(f"| {s} | {d} | {x} | {pl} | {t[pl]['dof']} | {one('helmert_diag')} | {one('revhelmert_diag')} | {rot('blockrot_diag')} | "
              f"{rot('fullrot_diag')} | {one('lw_identity')} | {one('proj_bindiag')} | {one('bin_shrunk_proj')} |")

print("\n### Invariance check (T in Helmert basis vs a random rotation of it, 10x10)\n")
print("| test | LW identity rel. diff | proj. bin-diag rel. diff | bin-basis rel. diff | Helmert+diag: T Helmert -> T rotated |")
print("|---|---|---|---|---|")
for k, t in J["tests"].items():
    c = t["10x10"]["invariance_check"]
    h = c["helmert_diag(non-invariant)"]
    print(f"| {k} | {c['lw_identity']['rel_diff']:.1e} | {c['proj_bindiag']['rel_diff']:.1e} | {c['bin_shrunk_proj']['rel_diff']:.1e} | "
          f"{h['T_helmert']:.1f} -> {h['T_rotated']:.1f} |")
