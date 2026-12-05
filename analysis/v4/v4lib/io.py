"""Catalogue loading (read-only on the run directories) with an optional .npz cache."""
import csv, glob, hashlib, json, os
import numpy as np
from . import inclusive as inc

ID_STRIDE = inc.ID_STRIDE
NTR = 20  # most-bound tracer IDs stored per subhalo
CACHE_VERSION = "v4"


class Model:
    """Arrays of one run.  All masses are in units of the particle mass of that run."""

    def __init__(self, d):
        self.__dict__.update(d)

    @property
    def is_cdm(self):
        return self.mhm is None

    @property
    def sigbar(self):
        """mean particle number per unit area"""
        return self.lattice ** 2 / self.box ** 2

    @property
    def spacing(self):
        return self.box / self.lattice


def _rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        r = csv.reader(f)
        h = [c.strip() for c in next(r)]
        return {k: i for i, k in enumerate(h)}, [row for row in r if row]


def _col(rows, i, typ=float):
    return np.array([typ(r[i]) for r in rows])


def read_meta(d):
    with open(os.path.join(d, "meta.json"), encoding="utf-8-sig") as f:
        m = json.load(f)
    dm = m.get("dm", {})
    wdm = dm.get("model", "cdm") != "cdm"
    sp = m.get("spectrum", {})
    return dict(dir=os.path.abspath(d), name=os.path.basename(os.path.normpath(d)), mp=float(m["particle_mass"]),
                lattice=int(m["lattice"]), box=float(m["box"]), seed=m.get("seed"),
                mhm=float(dm["M_hm_particles"]) if wdm else None, k_hm=float(dm["k_hm"]) if wdm else None,
                t_alpha=float(dm["alpha"]) if wdm else None, t_nu=float(dm["nu"]) if wdm else None,
                spec_n=float(sp.get("n", "nan")), spec_rc=float(sp.get("R_c", 0.0)),
                variant=(m.get("variant") or {}).get("name"))


def is_complete(d, need_flags=True):
    s = os.path.join(d, "subhalos")
    ok = all(os.path.isfile(os.path.join(s, f)) for f in ("hosts_a1.000.csv", "branches_a1.000.csv", "subhalos_a1.000.csv",
                                                           "subhalos_a1.000_extra.csv", "tree.csv"))
    ok = ok and os.path.isfile(os.path.join(d, "meta.json"))
    if need_flags:
        ok = ok and os.path.isfile(os.path.join(d, "COMPLETE")) and os.path.isfile(os.path.join(d, "PRUNED.txt"))
    return ok


def _load_raw(d):
    meta = read_meta(d)
    mp = meta["mp"]
    s = os.path.join(d, "subhalos")
    ix, rows = _rows(os.path.join(s, "hosts_a1.000.csv"))
    H = dict(h_id=_col(rows, ix["host_id"], int), h_central=np.array([int(float(r[ix["central_subhalo_id"]])) for r in rows]),
             h_nfof=_col(rows, ix["n_fof"]), h_mcen=_col(rows, ix["m_central"]) / mp, h_x=_col(rows, ix["x"]), h_y=_col(rows, ix["y"]),
             h_R=_col(rows, ix["R_host"]))
    ix, rows = _rows(os.path.join(s, "branches_a1.000.csv"))
    B = dict(b_id=_col(rows, ix["branch_id"], int), b_host=_col(rows, ix["host_id_at_a1"], int),
             b_surv=np.array([r[ix["status"]].strip() == "surviving" for r in rows]),
             b_ma1=_col(rows, ix["mass_a1"]) / mp, b_mpeak=_col(rows, ix["m_peak"]) / mp, b_vpeak=_col(rows, ix["v_peak"]),
             b_apeak=_col(rows, ix["a_peak"]), b_ainf=_col(rows, ix["a_infall"]), b_x=_col(rows, ix["x"]), b_y=_col(rows, ix["y"]),
             b_lasta=_col(rows, ix["last_a"]))
    # per-snapshot catalogues, in snapshot order
    files = sorted(f for f in glob.glob(os.path.join(s, "subhalos_a*.csv")) if not f.endswith("_extra.csv"))
    sid, shost, scen, smass, ssnap = [], [], [], [], []
    for k, f in enumerate(files):
        ix, rows = _rows(f)
        if not rows:
            continue
        i = _col(rows, ix["id"], int)
        if i[0] // ID_STRIDE != k:
            raise ValueError(f"{f}: ids do not start at snapshot index {k}")
        sid.append(i); shost.append(_col(rows, ix["host_id"], int)); scen.append(_col(rows, ix["is_central"], int))
        smass.append(_col(rows, ix["mass"]) / mp); ssnap.append(np.full(len(i), k))
    sid, shost, scen, smass, ssnap = (np.concatenate(v) for v in (sid, shost, scen, smass, ssnap))
    ix, rows = _rows(os.path.join(s, "tree.csv"))
    t_full = _col(rows, ix["subhalo_id"], int)  # already the full id (snapshot index * ID_STRIDE + row)
    t_desc = np.array([int(float(r[ix["desc_id"]])) if r[ix["desc_id"]].strip() not in ("", "nan", "NaN") else -1 for r in rows])
    t_main = _col(rows, ix["is_main_progenitor"], int)
    # inclusive masses
    order = np.argsort(sid)
    pos = np.searchsorted(sid[order], t_full)
    pos[pos >= len(sid)] = 0
    if not np.array_equal(sid[order][pos], t_full):
        raise ValueError(f"{d}: tree rows and snapshot catalogues do not correspond one to one")
    j = order[pos]  # catalogue row of every tree row
    br = inc.branch_of_rows(t_full, t_desc, t_main)
    m_incl = inc.inclusive_rows(ssnap, shost, scen, smass)
    pk = inc.branch_peaks(br, ssnap[j], scen[j], smass[j], m_incl[j])
    p = np.searchsorted(pk["id"], B["b_id"])
    p[p >= len(pk["id"])] = 0
    found = pk["id"][p] == B["b_id"]
    B["b_mpeak_incl"] = np.where(found, pk["m_peak_incl"][p], B["b_mpeak"])
    B["b_mpeak_tree"] = np.where(found, pk["m_peak_excl"][p], np.nan)
    B["b_first_sat"] = np.where(found, pk["first_sat_snap"][p], -1)
    B["b_swap"] = np.where(found, pk["swap_suspect"][p], False)
    # a = 1 inclusive mass and subhalo number of every FoF group
    last = ssnap == ssnap.max()
    hmax = int(max(H["h_id"].max(), shost[last].max())) + 1
    H["h_incl"] = np.bincount(shost[last], weights=smass[last], minlength=hmax)[H["h_id"]]
    H["h_nsub"] = np.bincount(shost[last], minlength=hmax)[H["h_id"]]
    # tracer IDs of every branch at its last snapshot
    tr = np.full((len(B["b_id"]), NTR), -1, np.int64)
    where = {int(b): i for i, b in enumerate(B["b_id"])}
    for f in sorted(glob.glob(os.path.join(s, "subhalos_a*_extra.csv"))):
        with open(f, newline="", encoding="utf-8-sig") as fh:
            r = csv.reader(fh)
            h = [c.strip() for c in next(r)]
            ci = h.index("most_bound_ids")
            for row in r:
                if not row:
                    continue
                i = where.get(int(row[0]))
                if i is not None:
                    t = row[ci].split()[:NTR]
                    tr[i, :len(t)] = [int(v) for v in t]
    B["b_tr"] = tr
    out = dict(meta=json.dumps(meta), n_snap=len(files))
    out.update(H); out.update(B)
    return out


def load_model(d, cache_dir=None):
    d = os.path.abspath(d)
    key = None
    if cache_dir:
        st = os.stat(os.path.join(d, "subhalos", "branches_a1.000.csv"))
        tag = f"{os.path.realpath(d)}|{st.st_mtime_ns}|{st.st_size}|{CACHE_VERSION}"
        key = os.path.join(cache_dir, hashlib.sha1(tag.encode()).hexdigest()[:16] + ".npz")
        if os.path.isfile(key):
            return _finish(dict(np.load(key, allow_pickle=False)), d)
    raw = _load_raw(d)
    if key:
        os.makedirs(cache_dir, exist_ok=True)
        np.savez_compressed(key, **raw)
    return _finish(raw, d)


def _finish(z, d=None):
    meta = json.loads(str(z["meta"]))
    out = dict(meta)
    if d:
        out["dir"] = d
        out["name"] = os.path.basename(os.path.normpath(d))
    for k, v in z.items():
        if k == "n_snap":
            out[k] = int(v)
        elif k != "meta":
            out[k] = np.asarray(v)
    return Model(out)


def find_models(exp_dir, need_flags=True):
    """Return (cdm_dir, {M_hm: wdm_dir}, [incomplete names]) for the models under exp_dir."""
    cdm, wdm, pending = None, {}, []
    if not os.path.isdir(exp_dir):
        return None, {}, []
    for name in sorted(os.listdir(exp_dir)):
        d = os.path.join(exp_dir, name)
        if not os.path.isfile(os.path.join(d, "meta.json")):
            continue
        if not is_complete(d, need_flags):
            pending.append(name)
            continue
        m = read_meta(d)
        if m["mhm"] is None:
            cdm = d
        else:
            wdm[m["mhm"]] = d
    return cdm, dict(sorted(wdm.items())), pending
