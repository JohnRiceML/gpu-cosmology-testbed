"""Three-dimensional reference suppression forms, expressed as quantiles in M/M_hm and in
Lagrangian radius R/R_hm = (M/M_hm)^(1/3).

Sources (no number here is new):
  * parametric forms f = [1 + (alpha M_hm/M)^beta]^gamma with the parameters used in
    paper/v3/scripts/v3_numbers.py section D;
  * Stuecker et al. 2022 (arXiv:2109.09760, Table 2) quantiles as derived by referee 3 and
    recorded in review/panel_findings.md section B (not recomputed);
  * COZMIC I "interval": the files of this project record only the posterior maximum
    (2.5, 0.9, -1.0) and the marginal medians (2.1, 1.0, -0.4) quoted by referee 3.  The interval
    reported here is the span between these two parameter sets, NOT a posterior credible interval.
"""

FORMS = [  # label, alpha, beta, gamma
    ("3D Lovell et al. 2014", 2.7, 1.0, -0.99),
    ("3D Lovell 2020, bound mass", 4.2, 2.5, -0.2),
    ("3D Lovell 2020, centrals", 2.3, 0.8, -1.0),
    ("3D COZMIC I, posterior maximum", 2.5, 0.9, -1.0),
    ("3D COZMIC I, marginal medians (referee 3)", 2.1, 1.0, -0.4),
]
PANEL = [  # label, (M20, M50, M80)/M_hm
    ("3D Stuecker et al. 2022, satellites (referee-derived)", (0.19, 1.12, 8.3)),
    ("3D Stuecker et al. 2022, haloes (referee-derived)", (0.36, 1.5, 7.7)),
]


def mq(alpha, beta, gamma, q):
    return alpha / (q ** (1.0 / gamma) - 1.0) ** (1.0 / beta)


def table():
    out = []
    for lab, a, b, g in FORMS:
        m = [mq(a, b, g, q) for q in (0.2, 0.5, 0.8)]
        out.append(dict(label=lab, dim=3, M=m, R=[x ** (1 / 3) for x in m], slope=-b * g, source="parametric form"))
    for lab, m in PANEL:
        out.append(dict(label=lab, dim=3, M=list(m), R=[x ** (1 / 3) for x in m], slope=None, source="panel_findings.md section B"))
    cz = [r for r in out if "COZMIC" in r["label"]]
    out.append(dict(label="3D COZMIC I, span of posterior maximum and marginal medians", dim=3,
                    M_lo=[min(r["M"][i] for r in cz) for i in range(3)], M_hi=[max(r["M"][i] for r in cz) for i in range(3)],
                    R_lo=[min(r["R"][i] for r in cz) for i in range(3)], R_hi=[max(r["R"][i] for r in cz) for i in range(3)],
                    source="span of the two recorded parameter sets; not a credible interval"))
    return out
