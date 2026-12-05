"""Round-3 literature stream: half-suppression quantiles of published 3D WDM calibrations,
recomputed from parameters re-read from the primary papers (see round3/literature.md).
Output: C:/cosmo-runs/analysis_v52/literature/literature_r50.json.  numpy-free, read-only."""
import json, os

def mq(a, b, g, q):            # f = [1 + (a M_hm/M)^b]^g  ->  M_q/M_hm with f = q
    return a / (q ** (1.0 / g) - 1.0) ** (1.0 / b)

FORMS = [  # label, sample, finder, mass, (alpha, beta, gamma), source location
    ("Schneider et al. 2012, eq. 28", "field haloes", "FoF b=0.2 (skid), no fragment cleaning (fit above upturn)", "FoF particle mass", (1.0, 1.0, -1.16), "arXiv:1112.0330 sec. 4.1 eq. (28), beta=1.16"),
    ("Lovell 2020, centrals", "central haloes", "FoF + SUBFIND, sphericity s<0.2 removed", "M200c", (2.3, 0.8, -1.0), "arXiv:2003.01125 sec. 3 / abstract, eq. (2)"),
    ("Lovell 2020, satellites", "subhaloes", "SUBFIND, sphericity s<0.2 removed", "SUBFIND bound mass M_SUBs", (4.2, 2.5, -0.2), "arXiv:2003.01125 sec. 3 / abstract, eq. (2)"),
    ("Lovell et al. 2014, eq. 8", "subhaloes within r200b of Aquarius-A host, z=0", "SUBFIND; sphericity + 0.5 M_lim (M_max) cleaning", "SUBFIND bound mass M_sub at z=0", (2.7, 1.0, -0.99), "arXiv:1308.1399 sec. 4.1 eq. (8): gamma=2.7, beta=0.99 (exponent printed +beta; suppression requires -beta)"),
    ("COZMIC I, posterior maximum", "subhaloes within R_vir of MW hosts", "Rockstar + consistent-trees", "peak virial mass M_sub,peak", (2.5, 0.9, -1.0), "arXiv:2410.03635 eq. (19) and (24); paper writes exponent -gamma with gamma=1.0"),
    ("He et al. 2023 (HBT+), final and unevolved", "subhaloes", "HBT+", "HBT+ self-bound mass", (2.3, 1.0, -0.68), "arXiv:2309.01109 sec. 4.2 (not proposed for Table 9; context only)"),
]
ST22 = {  # Stuecker et al. 2022 Table 2: M_f/M_hm = mu_f beta^nu_f
    "haloes (M200c)": [(0.2651, 0.3656), (1.638, -0.0994), (16.51, -0.9466)],
    "satellites (M_subfind)": [(0.1259, 0.4963), (1.134, -0.0110), (20.52, -1.1231)],
}
out = []
for lab, samp, fnd, mass, (a, b, g), src in FORMS:
    M = [mq(a, b, g, q) for q in (0.2, 0.5, 0.8)]
    out.append(dict(label=lab, sample=samp, finder=fnd, mass_definition=mass, alpha=a, beta=b, gamma=g,
                    M20=M[0], M50=M[1], M80=M[2], R20=M[0] ** (1 / 3), R50=M[1] ** (1 / 3), R80=M[2] ** (1 / 3), source=src))
for beta_c in (2.0, 2.24):
    for k, tab in ST22.items():
        M = [mu * beta_c ** nu for mu, nu in tab]
        out.append(dict(label=f"Stuecker et al. 2022, {k}, cutoff beta={beta_c}", sample=k, finder="sheet+release (S+R), FoF/SUBFIND with binding check",
                        mass_definition=k, M20=M[0], M50=M[1], M80=M[2], R20=M[0] ** (1 / 3), R50=M[1] ** (1 / 3), R80=M[2] ** (1 / 3),
                        source="arXiv:2109.09760 Table 2, eq. (16); beta=2.24 is Viel et al. 2005 2*nu, beta~2 per sec. 4.3"))
OUTD = os.path.join(os.environ.get("COSMO_RUNS", "C:/cosmo-runs"), "analysis_v52", "literature")   # round 4: configurable root
os.makedirs(OUTD, exist_ok=True)
with open(os.path.join(OUTD, "literature_r50.json"), "w") as f:
    json.dump(out, f, indent=1)
for r in out:
    print(f"{r['label']:<60} M50={r['M50']:.4f} R20={r['R20']:.3f} R50={r['R50']:.3f} R80={r['R80']:.3f}")
