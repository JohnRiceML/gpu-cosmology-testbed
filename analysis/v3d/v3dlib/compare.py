"""2D v4 versus 3D: side-by-side rows and a plain verdict."""
import json, math

# (label, 2D path in results_v4 headline, 3D extractor)
SHIFT_ROWS = [
    ("per-object shift, field, FoF mass", ("per_object_shift_window", "field", "fof"), ("field", "fof")),
    ("per-object shift, field, M200c", None, ("field", "m200c")),
    ("per-object shift, field, exclusive (central)", ("per_object_shift_window", "field", "excl"), ("field", "excl")),
    ("per-object shift, field, inclusive", ("per_object_shift_window", "field", "incl"), ("field", "incl")),
    ("mass-definition shift, field, excl/FoF same objects (2D: ratio of medians)", "REL", ("field_same_objects_fof_window", "excl_over_fof")),
    ("mass-definition shift, field, incl/FoF same objects (2D: ratio of medians)", "RELI", ("field_same_objects_fof_window", "incl_over_fof")),
    ("per-object shift, satellites, exclusive M_peak", ("per_object_shift_window", "sub", "excl"), ("sub", "excl")),
    ("per-object shift, satellites, exclusive M_peak pre-infall", None, ("sub", "excl_pre")),
    ("per-object shift, satellites, inclusive M_peak (pre-infall)", ("per_object_shift_window", "sub", "incl"), ("sub", "incl")),
    ("per-object shift, satellites, FoF M_peak (pre-infall)", None, ("sub", "fof")),
    ("per-object shift, satellites, M200c M_peak (pre-infall)", None, ("sub", "m200c")),
    ("per-object shift, satellites, exclusive at a=1", None, ("sub", "excl_a1")),
]
WINDOW_ROWS = [
    ("window count ratio, field, FoF, own mass", ("field", "fof"), ("field", "fof")),
    ("window count ratio, field, FoF, at CDM partner mass", ("field", "fof_partner"), ("field", "fof_partner")),
    ("window count ratio, field, M200c, own mass", None, ("field", "m200c")),
    ("window count ratio, field, M200c, at CDM partner mass", None, ("field", "m200c_partner")),
    ("window count ratio, field, exclusive, own mass", ("field", "excl"), ("field", "excl")),
    ("window count ratio, field, exclusive, at CDM partner mass", ("field", "excl_partner"), ("field", "excl_partner")),
    ("window count ratio, field, inclusive, own mass", ("field", "incl"), ("field", "incl")),
    ("window count ratio, field, inclusive, at CDM partner mass", ("field", "incl_partner"), ("field", "incl_partner")),
    ("window count ratio, satellites, exclusive M_peak, own mass", ("sub_all", "excl"), ("sub", "excl")),
    ("window count ratio, satellites, exclusive M_peak, at CDM partner mass", ("sub_all", "excl_partner"), ("sub", "excl_partner")),
    ("window count ratio, satellites, inclusive M_peak, own mass", ("sub_all", "incl"), ("sub", "incl")),
    ("window count ratio, satellites, inclusive M_peak, at CDM partner mass", ("sub_all", "incl_partner"), ("sub", "incl_partner")),
]
M50_ROWS = [
    ("M50/M_hm, field, FoF", ("field", "fof"), ("field", "fof")),
    ("M50/M_hm, field, M200c", None, ("field", "m200c")),
    ("M50/M_hm, field, exclusive", ("field", "excl"), ("field", "excl")),
    ("M50/M_hm, field, inclusive", ("field", "incl"), ("field", "incl")),
    ("M50/M_hm, field, exclusive at CDM partner mass", ("field", "excl_partner"), ("field", "excl_partner")),
    ("M50/M_hm, satellites, exclusive M_peak", ("sub_all", "excl"), ("sub", "excl")),
    ("M50/M_hm, satellites, inclusive M_peak", ("sub_all", "incl"), ("sub", "incl")),
]


def _g(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def load_2d(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["headline"]


def rows_for_model(h2, r3, model):
    """Rows (quantity, model, value_2d, err_2d, n_2d, value_3d, err_3d, n_3d, note)."""
    out = []
    for lab, p2, p3 in SHIFT_ROWS:
        if p2 in ("REL", "RELI"):
            a2 = _g(h2, "per_object_shift_window", model, "field", "excl" if p2 == "REL" else "incl") or {}
            b2 = _g(h2, "per_object_shift_window", model, "field", "fof") or {}
            v2r = e2r = None
            if a2.get("median") and b2.get("median"):
                v2r = a2["median"] / b2["median"]
                e2r = v2r * math.hypot((a2.get("err") or 0) / a2["median"], (b2.get("err") or 0) / b2["median"])
            v3 = _g(r3, "per_object", p3[0], p3[1]) or {}
            out.append((lab, model, v2r, e2r, None, v3.get("ratio"), v3.get("err"), v3.get("n"), ""))
            continue
        v2 = _g(h2, p2[0], model, p2[1], p2[2]) if p2 else None
        v3 = _g(r3, "per_object", p3[0], p3[1], "window")
        out.append((lab, model, _g(v2, "median"), _g(v2, "err"), _g(v2, "n"), _g(v3, "median"), _g(v3, "err"), _g(v3, "n"), ""))
    for lab, p2, p3 in WINDOW_ROWS:
        v2 = _g(h2, "excess_window_ratio", model, p2[0], p2[1]) if p2 else None
        v3 = _g(r3, "window", p3[0], p3[1])
        out.append((lab, model, _g(v2, "ratio"), _g(v2, "err"), _g(v2, "n_cdm"), _g(v3, "ratio"), _g(v3, "err"), _g(v3, "n_cdm"),
                    "3D window truncated at completeness" if _g(v3, "truncated_at_completeness") else ""))
    for lab, p2, p3 in M50_ROWS:
        v2 = _g(h2, "quantiles_M_over_Mhm", p2[0], p2[1], model, "M50") if p2 else None
        v3 = _g(r3, "quantiles", p3[0], p3[1], "M50")
        e2 = 0.5 * (v2["hi"] - v2["lo"]) if v2 and v2.get("hi") is not None and v2.get("lo") is not None else None
        e3 = 0.5 * (v3["hi"] - v3["lo"]) if v3 and v3.get("hi") is not None and v3.get("lo") is not None else None
        out.append((lab, model, _g(v2, "M"), e2, None, _g(v3, "best"), e3, None,
                    f"status 2D={_g(v2, 'status')} 3D={_g(v3, 'status')}"))
    return out


def _sig(v, e):
    return (v - 1.0) / e if (v is not None and e) else None


def _rel2d(h2, m, samp, d):
    """2D shift of definition d relative to FoF (field) or to inclusive (satellites, no FoF in 2D):
    ratio of the two window medians, error in quadrature (the 2D same-object ratio is not stored)."""
    ref = "fof" if samp == "field" else "incl"
    a = _g(h2, "per_object_shift_window", m, samp, d) or {}
    b = _g(h2, "per_object_shift_window", m, samp, ref) or {}
    if not a.get("median") or not b.get("median"):
        return None, None
    r = a["median"] / b["median"]
    e = r * math.hypot((a.get("err") or 0) / a["median"], (b.get("err") or 0) / b["median"])
    return r, e


def verdict(per_model, h2):
    """Plain-language verdict. The *mass-definition shift* is the shift in exclusive bound mass
    relative to the FoF mass of the same matched objects (exp(median ln r_excl - median ln r_fof)),
    which removes any definition-independent WDM/CDM mass difference. It is compared with the 2D
    ratio of the window medians shift_excl / shift_fof. Absolute shifts are reported as well."""
    lines, cases = [], []
    for m, r in sorted(per_model.items(), key=lambda t: float(t[0])):
        fo = _g(r, "per_object", "field_same_objects_fof_window") or {}
        ex_over = fo.get("excl_over_fof") or {}
        in_over = fo.get("incl_over_fof") or {}
        c_over = fo.get("m200c_over_fof") or {}
        fx = _g(r, "per_object", "field", "excl", "window") or {}
        ff = _g(r, "per_object", "field", "fof", "window") or {}
        sx = _g(r, "per_object", "sub", "excl", "window") or {}
        d2f = _g(h2, "per_object_shift_window", m, "field", "excl") or {}
        d2ff = _g(h2, "per_object_shift_window", m, "field", "fof") or {}
        d2s = _g(h2, "per_object_shift_window", m, "sub", "excl") or {}
        r2, e2 = _rel2d(h2, m, "field", "excl")
        lines.append(f"M_hm = {m} m_p:")
        lines.append(f"  absolute shifts (field): FoF 3D {fmt(ff.get('median'), ff.get('err'))} vs 2D {fmt(d2ff.get('median'), d2ff.get('err'))}; "
                     f"exclusive 3D {fmt(fx.get('median'), fx.get('err'))} vs 2D {fmt(d2f.get('median'), d2f.get('err'))}")
        lines.append(f"  mass-definition shift (field, same {fo.get('n')} objects): excl/FoF 3D {fmt(ex_over.get('ratio'), ex_over.get('err'))} vs 2D {fmt(r2, e2)}; "
                     f"incl/FoF 3D {fmt(in_over.get('ratio'), in_over.get('err'))}; M200c/FoF 3D {fmt(c_over.get('ratio'), c_over.get('err'))}")
        lines.append(f"  satellites, exclusive M_peak: 3D {fmt(sx.get('median'), sx.get('err'))} (n={sx.get('n')}) vs 2D {fmt(d2s.get('median'), d2s.get('err'))}")
        if ex_over.get("ratio") and ex_over.get("err"):
            v, e = ex_over["ratio"], ex_over["err"]
            sig = (v - 1) / e
            z = frac = None
            if r2:
                l3, l2 = math.log(v), math.log(r2)
                z = (l3 - l2) / math.hypot(e / v, (e2 or 0) / r2)
                frac = l3 / l2 if l2 else None
            cases.append(dict(model=m, sample="field excl/FoF", shift3=v, err3=e, sig3=sig, shift2=r2, err2=e2, z_3d_minus_2d=z, ln_ratio_3d_over_2d=frac))
            lines.append(f"  -> 3D mass-definition shift {sig:+.1f} sigma from 1; ln(shift) 3D/2D = {frac if frac is None else round(frac, 2)}; "
                         f"3D - 2D = {z if z is None else round(z, 1)} sigma")
    summary = []
    if not cases:
        summary.append("No verdict: not enough matched objects in the window.")
    else:
        pres = [c for c in cases if c["sig3"] > 2]
        same = [c for c in cases if c["z_3d_minus_2d"] is not None and abs(c["z_3d_minus_2d"]) < 2]
        summary.append(f"Exclusive-over-FoF shift > 1 at > 2 sigma in {len(pres)} of {len(cases)} models; consistent with the 2D size (|z| < 2) in {len(same)} of {len(cases)}.")
        fr = [c["ln_ratio_3d_over_2d"] for c in cases if c["ln_ratio_3d_over_2d"] is not None]
        if fr:
            summary.append(f"Size of the 3D mass-definition shift relative to 2D (ratio of ln shifts): {', '.join(f'{x:.2f}' for x in fr)}.")
    return dict(lines=lines, summary=summary, cases=cases)


def fmt(v, e):
    if v is None:
        return "n/a"
    return f"{v:.3f} +/- {e:.3f}" if e is not None else f"{v:.3f}"
