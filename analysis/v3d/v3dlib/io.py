"""Load the a = 1 products of one subfind3d run directory (``<run>/finder``), read-only.

Arrays (masses in particles of the run):
  groups  h_*: n_fof, central (sub index, -1), n_sub, excl (central exclusive bound mass), incl
          (central + satellites), m200c, r200c, m200m, r200m, pos (centre, comoving Mpc/h)
  subs    s_*: gid, is_central, n_bound, pos, vmax, most_bound_id; tracers s_tr (n, 20), -1 padded
  branches b_*: id, surviving, end_snap, end_sid, host (gid at a = 1, -1), a_infall, born_sat,
          n_last, mpeak_excl (whole branch), mpeak_excl_pre, mpeak_incl_pre, mpeak_fof_pre,
          mpeak_m200c_pre, mpeak_m200m_pre, vpeak, pos; tracers b_tr (end subhalo's most bound IDs)
  maps    group_of_id, sub_of_id (a = 1, by particle ID; -1 none), loaded lazily
"""
import csv, glob, json, os
import numpy as np

NONE = 0xFFFFFFFF
ID_STRIDE = 100_000_000


class Run:
    def __init__(self, d):
        self.__dict__.update(d)

    @property
    def is_cdm(self):
        return not self.mhm

    @property
    def spacing(self):
        return self.box / self.n_side

    def maps(self):
        """(sub_of_id, group_of_id) at a = 1 as int64 with -1 for none."""
        b = np.fromfile(os.path.join(self.finder, "catalogs", f"maps_{self.tag}.bin"), dtype=np.uint8)
        assert bytes(b[:8]) == b"S3DMAPS1"
        n = int(np.frombuffer(b[8:16].tobytes(), "<u8")[0])
        v = np.frombuffer(b[16:16 + 8 * n].tobytes(), "<u4").astype(np.int64)
        v[v == NONE] = -1
        return v[:n], v[n:]


def _csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        h = [c.strip() for c in next(r)]
        rows = [row for row in r if row]
    return {k: [row[i] for row in rows] for i, k in enumerate(h)}


def _num(col, typ=float):
    return np.array([typ(float(x)) for x in col]) if col else np.zeros(0, typ)


def _tracers(path, magic, with_ids=False):
    b = np.fromfile(path, dtype=np.uint8)
    assert bytes(b[:8]) == magic, path
    n, k = (int(x) for x in np.frombuffer(b[8:16].tobytes(), "<u4"))
    if with_ids:
        rec = np.frombuffer(b[16:16 + n * (8 + 4 * k)].tobytes(), dtype=np.dtype([("id", "<u8"), ("tr", "<u4", (k,))]))
        ids, tr = rec["id"].astype(np.int64), rec["tr"].astype(np.int64)
    else:
        ids, tr = None, np.frombuffer(b[16:16 + 4 * n * k].tobytes(), "<u4").reshape(n, k).astype(np.int64)
    tr[tr == NONE] = -1
    return ids, tr


def last_tag(finder):
    cats = sorted(glob.glob(os.path.join(finder, "catalogs", "cat_a*.json")))
    if not cats:
        raise FileNotFoundError(f"{finder}: no catalogues")
    tags = sorted((float(os.path.basename(c)[5:-5]), os.path.basename(c)[4:-5]) for c in cats)
    return tags[-1][1], len(tags)


def is_complete(finder):
    return os.path.isfile(os.path.join(finder, "FINDER_DONE.json")) and os.path.isfile(os.path.join(finder, "branches.csv"))


def load(finder, name=None):
    """Load a run from its finder output directory."""
    tag, nsnap = last_tag(finder)
    with open(os.path.join(finder, "catalogs", f"cat_{tag}.json"), encoding="utf-8") as f:
        meta = json.load(f)
    d = dict(finder=os.path.abspath(finder), name=name or os.path.basename(os.path.dirname(os.path.abspath(finder))), tag=tag,
             n_snap=nsnap, a=float(meta["a"]), n_side=int(meta["n_side"]), box=float(meta["box"]), mp=float(meta["particle_mass"]),
             eps=float(meta["softening"]), seed=int(meta["seed"]), mhm=float(meta["M_hm_particles"]) or None,
             omega_m=float(meta["omega_m"]), h=float(meta["h"]))
    g = _csv(os.path.join(finder, "catalogs", f"groups_{tag}.csv"))
    d.update(h_nfof=_num(g["n_fof"]), h_central=_num(g["central_sid"], int), h_nsub=_num(g["n_sub"]), h_excl=_num(g["m_excl_central"]),
             h_incl=_num(g["m_incl"]), h_m200c=_num(g["m200c"]), h_r200c=_num(g["r200c"]), h_m200m=_num(g["m200m"]), h_r200m=_num(g["r200m"]),
             h_pos=np.stack([_num(g["x"]), _num(g["y"]), _num(g["z"])], 1) if g["x"] else np.zeros((0, 3)))
    s = _csv(os.path.join(finder, "catalogs", f"subs_{tag}.csv"))
    d.update(s_gid=_num(s["gid"], int), s_cen=_num(s["is_central"], int).astype(bool), s_n=_num(s["n_bound"]), s_vmax=_num(s["vmax"]),
             s_mbid=_num(s["most_bound_id"], int),
             s_pos=np.stack([_num(s["x"]), _num(s["y"]), _num(s["z"])], 1) if s["x"] else np.zeros((0, 3)))
    d["s_tr"] = _tracers(os.path.join(finder, "catalogs", f"tracers_{tag}.bin"), b"S3DTRAC1")[1]
    b = _csv(os.path.join(finder, "branches.csv"))
    d.update(b_id=_num(b["branch_id"], int), b_surv=np.array([x == "surviving" for x in b["status"]]), b_end_snap=_num(b["end_snap"], int),
             b_end_sid=_num(b["end_sid"], int), b_host=_num(b["host_gid_at_last"], int), b_ainf=_num(b["a_infall"]),
             b_born_sat=_num(b["born_satellite"], int).astype(bool), b_nlast=_num(b["n_last"]), b_mpeak=_num(b["mpeak_excl"]),
             b_excl_pre=_num(b["mpeak_excl_pre"]), b_incl_pre=_num(b["mpeak_incl_pre"]), b_fof_pre=_num(b["mpeak_fof_pre"]),
             b_m200c_pre=_num(b["mpeak_m200c_pre"]), b_m200m_pre=_num(b["mpeak_m200m_pre"]), b_vpeak=_num(b["vpeak"]),
             b_pos=np.stack([_num(b["x"]), _num(b["y"]), _num(b["z"])], 1) if b["x"] else np.zeros((0, 3)))
    ids, tr = _tracers(os.path.join(finder, "branch_tracers.bin"), b"S3DBTRC1", with_ids=True)
    if not np.array_equal(ids, d["b_id"]):
        raise ValueError(f"{finder}: branch_tracers.bin and branches.csv disagree")
    d["b_tr"] = tr
    # surviving branch of each a = 1 subhalo
    last = d["b_end_snap"].max() if len(d["b_end_snap"]) else 0
    sub_branch = np.full(len(d["s_n"]), -1, np.int64)
    k = d["b_surv"] & (d["b_end_snap"] == last)
    sub_branch[d["b_end_sid"][k]] = np.where(k)[0]
    d["s_branch"] = sub_branch
    d["b_is_central_a1"] = np.zeros(len(d["b_id"]), bool)
    d["b_is_central_a1"][k] = d["s_cen"][d["b_end_sid"][k]]
    return Run(d)


def discover(root):
    """Finished runs under root: {name: finder dir} for <root>/<name>/finder with FINDER_DONE.json."""
    out = {}
    for f in sorted(glob.glob(os.path.join(root, "*", "finder"))):
        if is_complete(f):
            out[os.path.basename(os.path.dirname(f))] = f
    return out
