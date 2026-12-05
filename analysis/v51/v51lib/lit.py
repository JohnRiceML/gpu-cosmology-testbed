"""C7: literature comparison table, rebuilt from the reference values already in the project
(analysis/v4/v4lib/refs3d.py; no new numbers are introduced here).

Every row carries its sample (field/central vs satellite), finder and mass definition with the
provenance of that label. Labels that are only stated by the Gemini referee R3 (v4 review) or
by the v3 draft, and were not checked against the primary paper, are marked UNVERIFIED; labels
that no project file states are 'unknown'.
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "v4"))
from v4lib import refs3d  # noqa: E402

R3 = "Gemini referee R3 (v4 review, r3_wdm.md Major Issue 2); UNVERIFIED against the primary paper"
V3 = "paper_v3.md section 8 ('peak bound mass, bound mass, and for Stuecker et al. a different halo definition'); UNVERIFIED"

META = {
    "3D Lovell et al. 2014": dict(sample="satellites (Milky-Way-mass hosts)", finder="SUBFIND", mass_definition="bound mass (R3: z = 0 bound mass; v3 draft lists 'peak bound mass' among the published definitions -- unresolved)",
                                  label_source=R3 + "; " + V3, include=True,
                                  note="CORRECTED (round 3, paper/v5/round3/literature.md): the earlier note, taken from Gemini referee R3, claimed that Lovell et al. 2014 matched WDM and CDM haloes by particle IDs and found a 20-40% per-object mass deficit. That is not supported by the paper: Lovell et al. 2014 match subhaloes between resolutions by Lagrangian-region overlap and across WDM/CDM only by position and mass, and report no per-object WDM/CDM mass ratio. The per-object particle-ID matching and a WDM M200 deficit of up to ~30% are from Bose et al. 2016 (MNRAS 455, 318, sec. 2.2, 3.3). Parameters (2.7, 1.0, -0.99) from eq. 8, exponent sign taken as suppressing (the paper prints +beta)."),
    "3D Lovell 2020, bound mass": dict(sample="satellites", finder="SUBFIND (per R3: 'bound mass')", mass_definition="bound mass", label_source=R3, include=True, note=""),
    "3D Lovell 2020, centrals": dict(sample="field / central haloes", finder="unknown (same paper as the satellite entry; not stated in project files)", mass_definition="unknown",
                                     label_source=R3 + " (states it is the central/field counterpart of the satellite fit)", include=True,
                                     note="restored: present in results_v4.json / figures_v4.json but dropped from Table 10 of v4"),
    "3D COZMIC I, posterior maximum": dict(sample="satellites", finder="Rockstar (per R3)", mass_definition="peak virial mass M_peak (per R3)", label_source=R3, include=True, note="posterior maximum (alpha, beta, gamma) = (2.5, 0.9, -1.0)"),
    "3D COZMIC I, marginal medians (referee 3)": dict(sample="satellites", finder="Rockstar (per R3)", mass_definition="peak virial mass M_peak (per R3)", label_source=R3, include=False,
                                                      note="DROPPED: the 1D marginal medians (2.1, 1.0, -0.4) plugged into the suppression form are not a point of the joint posterior "
                                                           "(the parameters are degenerate); this curve is not a COZMIC I result. A posterior envelope would need the COZMIC I samples, which the project does not have."),
    "3D Stuecker et al. 2022, satellites (referee-derived)": dict(sample="satellites", finder="unknown (v3 draft: 'a different halo definition')", mass_definition="unknown", label_source=V3, include=False,
                                                                  note="DROPPED in v5 (and include=False from v5.1): quantiles derived by an earlier (v3) AI referee from arXiv:2109.09760 Table 2, not recomputed"),
    "3D Stuecker et al. 2022, haloes (referee-derived)": dict(sample="field haloes", finder="unknown (v3 draft: 'a different halo definition')", mass_definition="unknown", label_source=V3, include=False,
                                                              note="DROPPED in v5 (and include=False from v5.1): quantiles derived by an earlier (v3) AI referee, not recomputed"),
}


def table():
    rows = []
    for r in refs3d.table():
        if "M" not in r:
            continue                          # drop the COZMIC 'span' row (built from the plug-in curve)
        m = META.get(r["label"], dict(sample="unknown", finder="unknown", mass_definition="unknown", label_source="none", include=True, note=""))
        rows.append(dict(label=r["label"].replace(" (referee 3)", "").replace(" (referee-derived)", ""), M20=r["M"][0], M50=r["M"][1], M80=r["M"][2],
                         R20=r["R"][0], R50=r["R"][1], R80=r["R"][2], low_mass_slope=r.get("slope"), value_source=r["source"], **m))
    return rows


def published_r50_range(rows, sample=None):
    use = [r for r in rows if r["include"] and (sample is None or r["sample"].startswith(sample))]
    if not use:
        return None
    return min(r["R50"] for r in use), max(r["R50"] for r in use), [r["label"] for r in use]
