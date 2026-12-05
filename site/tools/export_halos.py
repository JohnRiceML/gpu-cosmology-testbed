"""Export a few real matched CDM/WDM halo pairs (128^3/L20, seed 42, M_hm = 3000 m_p) for the site's
3D "halo anatomy" and "AHF unbinding" viewers (visualisation plus exact per-pair bookkeeping).

For every chosen pair and each model it writes:
  - the group's bound particles (central, satellites, FoF-unbound members) as int16 positions relative to
    the group centre (minimum image), a u16 local label (0 = central, k = k-th satellite, 65535 = in the
    FoF group but unbound) and a u8 flag byte: bit0 inside r200c; bit1/bit2 subtracted from the AHF host
    at VescTune 1.5/1.0; bit3/bit4 member of an AHF direct subhalo (>= 20) at 1.5/1.0, host or not;
    bit5/bit6 member of the AHF host at 1.5/1.0. Groups above --cap particles are uniformly subsampled for
    display only; all bookkeeping below uses the full counts.
  - per satellite: bound particles n, particles inside r200c n_in, whether its centre is inside r200c,
    its position relative to the group centre.
  - group counts: FoF, inclusive (all bound), central exclusive, group-bound inside r200c, central inside.
  - AHF (both VescTune catalogues): host npart, and per direct subhalo with npart >= 20: npart, particles
    inside the AHF host, the owner class in our catalogue (central / sat_cin / sat_cout / other), position.

The page recomputes excl/FoF (whole group, at any depth T = M_hm/R), the r200c whole-subhalo estimator
and the AHF excl/incl from these numbers, so every readout is exact for the pair shown.

usage: python site/tools/export_halos.py [--n-pairs 6] [--cap 24000]
writes site/assets/halos3d.json and site/assets/halos3d.bin
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.dirname(HERE)
REPO = os.path.dirname(SITE)
for p in ("analysis/v3d", "analysis/v4", "analysis/v51", "analysis/ahf"):
    sys.path.insert(0, os.path.join(REPO, *p.split("/")))
from v3dlib import io as io3  # noqa: E402
from v51lib import d3, estimators as es  # noqa: E402
import ahf_crosscheck as X  # noqa: E402

ROOT = r"C:\cosmo-runs\exp-3d"
AHF15 = r"D:\cargo-target\tmp\ahf\npz"
AHF10 = r"D:\cargo-target\tmp\ahf\npz_vesc10"
MHM = 3000.0
TOL = 1 - 1e-4


def mimg(dv, box):
    return (dv + box / 2) % box - box / 2


def ahf_block(A, q, M, g, sub_of, sats_cin, sats_all, centre):
    i = int(q["row"][g])
    if i < 0:
        z = np.zeros(0, np.int64)
        return None, (z, z, z)
    host = A.members(i)
    cs = int(M.h_central[g])
    out, sub_ids, raw_ids = [], [], []
    for k in A.kids.get(i, []):
        if A.npart[k] < 20:
            continue
        ks = A.members(k)
        inh = np.intersect1d(ks, host)
        sub_ids.append(inh)
        raw_ids.append(ks)
        o = sub_of[ks]; o = o[o >= 0]
        if o.size:
            v, c = np.unique(o, return_counts=True)
            s = int(v[np.argmax(c)])
            kind = "central" if s == cs else ("sat_cin" if s in sats_cin else ("sat_cout" if s in sats_all else "other"))
        else:
            kind = "unbound"
        rel = mimg(np.asarray(A.pos[k], float) - centre, M.box)
        out.append(dict(n=int(A.npart[k]), n_host=int(len(inh)), owner=kind, pos=[round(float(x) * 1000, 1) for x in rel]))
    ids = np.unique(np.concatenate(sub_ids)) if sub_ids else np.zeros(0, np.int64)
    raw = np.unique(np.concatenate(raw_ids)) if raw_ids else np.zeros(0, np.int64)
    return dict(host_n=int(len(host)), host_sub=int(len(ids)), subs=sorted(out, key=lambda d: -d["n"])), (ids, raw, host)


def model_block(M, A15, q15, A10, q10, g, pos, sub_of, grp_of, sats_of, rng, cap, buf):
    c = np.asarray(M.h_pos[g], float)
    R = float(M.h_r200c[g])
    cs = int(M.h_central[g])
    sats = np.array(sats_of.get(int(g), []), np.int64)
    sats = sats[np.argsort(-M.s_n[sats])] if len(sats) else sats
    mem = np.where(grp_of == g)[0]                       # particle IDs in the FoF group
    rel = mimg(pos[mem].astype(np.float64) - c, M.box)
    r = np.sqrt((rel ** 2).sum(1))
    so = sub_of[mem]
    inR = r < R
    lab = np.full(len(mem), 65535, np.int64)
    lab[so == cs] = 0
    sat_list = []
    for j, s in enumerate(sats, start=1):
        m = so == s
        lab[m] = j
        dv = mimg(np.asarray(M.s_pos[s], float) - c, M.box)
        sat_list.append(dict(n=int(M.s_n[s]), n_in=int((m & inR).sum()), cin=bool(np.sqrt((dv ** 2).sum()) < R),
                             pos=[round(float(x) * 1000, 1) for x in dv]))
        assert int(m.sum()) == int(M.s_n[s]), (s, int(m.sum()), M.s_n[s])
    sats_cin = set(int(s) for s, d in zip(sats, sat_list) if d["cin"])
    sats_all = set(int(s) for s in sats)
    a15, ids15 = ahf_block(A15, q15, M, g, sub_of, sats_cin, sats_all, c)
    a10, ids10 = ahf_block(A10, q10, M, g, sub_of, sats_cin, sats_all, c)
    # bit0 inside r200c; bit1/bit2 subtracted from the AHF host (host member in a direct subhalo >= 20) at 1.5/1.0;
    # bit3/bit4 member of such an AHF subhalo at 1.5/1.0 (whether or not the host keeps it); bit5/bit6 AHF host member at 1.5/1.0
    isin = lambda x: np.isin(mem, x).astype(np.uint8)
    flag = (inR.astype(np.uint8) | (isin(ids15[0]) << 1) | (isin(ids10[0]) << 2) | (isin(ids15[1]) << 3) | (isin(ids10[1]) << 4)
            | (isin(ids15[2]) << 5) | (isin(ids10[2]) << 6))
    # AHF-subtracted particles that are not FoF members are not drawn (they are few; counts stay exact).
    bound = so >= 0
    info = dict(r200c=round(R * 1000, 2), nfof=int(M.h_nfof[g]), incl=int(M.h_incl[g]), excl=int(M.h_excl[g]),
                incl_R=int((bound & inR).sum()), cen_R=int(((so == cs) & inR).sum()), n_unbound=int((~bound).sum()),
                sats=sat_list, ahf15=a15, ahf10=a10)
    assert info["excl"] == int((so == cs).sum()), (info["excl"], int((so == cs).sum()))
    keep = np.arange(len(mem))
    if len(mem) > cap:
        keep = np.sort(rng.choice(len(mem), cap, replace=False))
    ext = float(np.abs(rel[keep]).max()) * 1.0001
    q = np.round(rel[keep] / ext * 32767).astype("<i2")
    info.update(n_draw=int(len(keep)), ext=round(ext * 1000, 3), off=int(sum(len(b) for b in buf)))
    blob = q.tobytes() + lab[keep].astype("<u2").tobytes() + flag[keep].astype(np.uint8).tobytes()
    buf.append(blob + bytes(1) * (-len(blob) % 4))          # keep every block 4-byte aligned for typed arrays
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pairs", type=int, default=6)
    ap.add_argument("--cap", type=int, default=24000)
    a = ap.parse_args()
    rng = np.random.default_rng(11)
    cfg = d3.Cfg()
    C = io3.load(os.path.join(ROOT, "cdm_s42", "finder"), "cdm_s42")
    W = io3.load(os.path.join(ROOT, "wdm3000_s42", "finder"), "wdm3000_s42")
    P = d3.prepare(C, W, cfg)
    iw, ic = P["iw"], P["ic"]
    k = d3.window_mask(W.h_nfof[iw], C.h_nfof[ic], MHM, cfg)
    aw, bc = iw[k], ic[k]
    A = {(m, v): X.AHF(os.path.join(d, f"{run}.npz")) for m, run in (("c", "cdm_s42"), ("w", "wdm3000_s42"))
         for v, d in (("15", AHF15), ("10", AHF10))}
    Q = {(m, v): X.group_quantities(A[(m, v)], M, [20.0]) for (m, v) in A for M in ([C] if m == "c" else [W])}
    ok = (Q[("w", "15")]["row"][aw] >= 0) & (Q[("c", "15")]["row"][bc] >= 0)
    aw, bc = aw[ok], bc[ok]
    print("window pairs with AHF centrals:", len(aw))
    # per-pair native excl/FoF double ratio and AHF central-owned objects (VescTune 1.5)
    satc, satw = d3.satellites_a1(C), d3.satellites_a1(W)
    lr = np.log((W.h_excl[aw] / W.h_nfof[aw]) / (C.h_excl[bc] / C.h_nfof[bc]))
    pos_c = d3.read_positions(os.path.join(ROOT, "cdm_s42"))
    pos_w = d3.read_positions(os.path.join(ROOT, "wdm3000_s42"))
    sub_c, grp_c = C.maps()
    sub_w, grp_w = W.maps()
    so_c, so_w = {}, {}
    for s in np.where(~C.s_cen & (C.s_gid >= 0))[0]:
        so_c.setdefault(int(C.s_gid[s]), []).append(s)
    for s in np.where(~W.s_cen & (W.s_gid >= 0))[0]:
        so_w.setdefault(int(W.s_gid[s]), []).append(s)
    n_cen = []
    for g in bc:
        blk, _ = ahf_block(A[("c", "15")], Q[("c", "15")], C, g, sub_c,
                           set(), set(int(s) for s in so_c.get(int(g), [])), np.asarray(C.h_pos[g], float))
        n_cen.append(sum(1 for d in blk["subs"] if d["owner"] == "central"))
    n_cen = np.array(n_cen)
    order = []
    def add(i):
        if i not in order and len(order) < a.n_pairs:
            order.append(int(i))
    add(np.argmax(C.h_nfof[bc]))                                     # most massive pair
    add(np.argmax(lr))                                               # strongest bias
    for i in np.argsort(-n_cen):                                     # central-embedded AHF objects
        if n_cen[i] > 0:
            add(i)
        if sum(n_cen[j] > 0 for j in order) >= 3:
            break
    add(np.argsort(lr)[len(lr) // 2])                                # typical pair
    add(np.argmin(np.abs(lr)))                                       # no bias
    for i in np.argsort(np.abs(lr - np.median(lr))):                 # then the most typical pairs
        add(i)
    print("AHF central-owned objects per pair (VescTune 1.5):", sorted(n_cen.tolist(), reverse=True)[:8], "total", int(n_cen.sum()))
    buf, pairs = [], []
    for i in order:
        g_c, g_w = int(bc[i]), int(aw[i])
        cb = model_block(C, A[("c", "15")], Q[("c", "15")], A[("c", "10")], Q[("c", "10")], g_c, pos_c, sub_c, grp_c, so_c, rng, a.cap, buf)
        wb = model_block(W, A[("w", "15")], Q[("w", "15")], A[("w", "10")], Q[("w", "10")], g_w, pos_w, sub_w, grp_w, so_w, rng, a.cap, buf)
        # cross-check the native whole-group double ratio and the depth-15 version against the paper's estimator
        t15 = MHM / 15
        ec15 = es.excl_with_threshold(C.h_excl, satc[0], satc[1], np.full(len(C.h_nfof), t15))[g_c]
        ew15 = es.excl_with_threshold(W.h_excl, satw[0], satw[1], np.full(len(W.h_nfof), t15))[g_w]
        mine = lambda b, t: b["excl"] + sum(s["n"] for s in b["sats"] if s["n"] < t * TOL)
        assert abs(mine(cb, t15) - ec15) < 0.5 and abs(mine(wb, t15) - ew15) < 0.5, (mine(cb, t15), ec15, mine(wb, t15), ew15)
        pairs.append(dict(id=len(pairs), lr_native=round(float(lr[i]), 5), n_ahf_central_15=int(n_cen[i]), cdm=cb, wdm=wb))
        print(f"pair {len(pairs)-1}: FoF {cb['nfof']}/{wb['nfof']}  r={np.exp(lr[i]):.3f}  sats {len(cb['sats'])}/{len(wb['sats'])}"
              f"  AHF central-owned(1.5) {n_cen[i]}  drawn {cb['n_draw']}+{wb['n_draw']}")
    meta = dict(note="Real matched pairs, 128^3/L20 seed 42, CDM vs M_hm = 3000 m_p. Lengths in h^-1 kpc. "
                     "Exported by site/tools/export_halos.py.", mhm=MHM, mp=float(C.mp), box=float(C.box) * 1000,
                n_window_pairs=int(len(aw)), record="int16 xyz[n] (scaled by ext), u16 label[n], u8 flag[n]", pairs=pairs)
    with open(os.path.join(SITE, "assets", "halos3d.bin"), "wb") as f:
        for b in buf:
            f.write(b)
    json.dump(meta, open(os.path.join(SITE, "assets", "halos3d.json"), "w"), separators=(",", ":"))
    print("wrote halos3d.bin", sum(len(b) for b in buf) / 1e6, "MB; json", os.path.getsize(os.path.join(SITE, "assets", "halos3d.json")) / 1e3, "kB")


if __name__ == "__main__":
    main()
