"""2D catalogue loader for v5: the v4 loader (analysis/v4/v4lib/io.py) plus, per branch,
  b_mpeak_excl_pre   max exclusive bound mass over the snapshots BEFORE the branch is first a
                     satellite (NaN if the branch is a satellite from its first snapshot);
  b_mpeak_incl_pure  max inclusive mass over the same pre-infall snapshots, WITHOUT the v4
                     floor max(., whole-branch exclusive M_peak) (NaN if no pre-infall snapshot);
  b_snap_peak_excl   snapshot index of the whole-branch exclusive peak;
  b_peak_post_infall whole-branch exclusive peak reached at or after first infall.
Everything else (and the cache key scheme) as in v4; the cache files carry the tag v5.
"""
import csv, glob, hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "v4"))
from v4lib import io as io4, inclusive as inc  # noqa: E402

CACHE_VERSION = "v5a"


def _extra_peaks(d, B):
    """Per-branch pre-infall peaks from the snapshot catalogues and tree.csv of model dir d."""
    s = os.path.join(d, "subhalos")
    files = sorted(f for f in glob.glob(os.path.join(s, "subhalos_a*.csv")) if not f.endswith("_extra.csv"))
    sid, shost, scen, smass, ssnap = [], [], [], [], []
    for k, f in enumerate(files):
        ix, rows = io4._rows(f)
        if not rows:
            continue
        sid.append(io4._col(rows, ix["id"], int)); shost.append(io4._col(rows, ix["host_id"], int))
        scen.append(io4._col(rows, ix["is_central"], int)); smass.append(io4._col(rows, ix["mass"]))
        ssnap.append(np.full(len(rows), k))
    sid, shost, scen, smass, ssnap = (np.concatenate(v) for v in (sid, shost, scen, smass, ssnap))
    ix, rows = io4._rows(os.path.join(s, "tree.csv"))
    t_full = io4._col(rows, ix["subhalo_id"], int)
    t_desc = np.array([int(float(r[ix["desc_id"]])) if r[ix["desc_id"]].strip() not in ("", "nan", "NaN") else -1 for r in rows])
    t_main = io4._col(rows, ix["is_main_progenitor"], int)
    order = np.argsort(sid)
    pos = np.searchsorted(sid[order], t_full)
    pos[pos >= len(sid)] = 0
    j = order[pos]
    br = inc.branch_of_rows(t_full, t_desc, t_main)
    m_incl = inc.inclusive_rows(ssnap, shost, scen, smass)
    snap, cen, me, mi = ssnap[j], scen[j].astype(bool), smass[j], m_incl[j]
    ub, inv = np.unique(br, return_inverse=True)
    n = len(ub)
    big = np.iinfo(np.int64).max
    fs = np.full(n, big)
    np.minimum.at(fs, inv[~cen], snap[~cen])
    pre = snap < fs[inv]
    pe = np.full(n, -np.inf); pi = np.full(n, -np.inf); pk = np.zeros(n)
    np.maximum.at(pe, inv[pre], me[pre])
    np.maximum.at(pi, inv[pre], mi[pre])
    np.maximum.at(pk, inv, me)
    # snapshot of the whole-branch peak (first occurrence)
    at_pk = me >= pk[inv] - 1e-9 * np.maximum(pk[inv], 1)
    spk = np.full(n, big)
    np.minimum.at(spk, inv[at_pk], snap[at_pk])
    p = np.searchsorted(ub, B["b_id"]); p[p >= n] = 0
    found = ub[p] == B["b_id"]
    mp_unit = 1.0  # masses converted below
    out = dict(b_mpeak_excl_pre=np.where(found & np.isfinite(pe[p]), pe[p], np.nan),
               b_mpeak_incl_pure=np.where(found & np.isfinite(pi[p]), pi[p], np.nan),
               b_snap_peak_excl=np.where(found, spk[p], -1),
               b_peak_post_infall=np.where(found & (fs[p] != big), spk[p] >= fs[p], False))
    return out


def load_model(d, cache_dir=None):
    """v4 Model with the extra v5 branch fields (masses in particles of the run)."""
    d = os.path.abspath(d)
    key = None
    if cache_dir:
        st = os.stat(os.path.join(d, "subhalos", "branches_a1.000.csv"))
        tag = f"{os.path.realpath(d)}|{st.st_mtime_ns}|{st.st_size}|{CACHE_VERSION}"
        key = os.path.join(cache_dir, hashlib.sha1(tag.encode()).hexdigest()[:16] + ".npz")
        if os.path.isfile(key):
            return io4._finish(dict(np.load(key, allow_pickle=False)), d)
    raw = io4._load_raw(d)
    mp = json.loads(str(raw["meta"]))["mp"]
    ex = _extra_peaks(d, raw)
    for k in ("b_mpeak_excl_pre", "b_mpeak_incl_pure"):
        ex[k] = ex[k] / mp
    raw.update(ex)
    if key:
        os.makedirs(cache_dir, exist_ok=True)
        np.savez_compressed(key, **raw)
    return io4._finish(raw, d)


def satellites_a1(M):
    """(group row, a = 1 bound mass) of every surviving non-central subhalo at a = 1."""
    o = np.argsort(M.h_id)
    p = np.searchsorted(M.h_id[o], M.b_host)
    p[p >= len(o)] = 0
    hrow = np.where(M.h_id[o][p] == M.b_host, o[p], -1)
    ok = M.b_surv & (hrow >= 0)
    ok &= M.b_id != M.h_central[np.where(hrow >= 0, hrow, 0)]
    return hrow[ok], M.b_ma1[ok]
