"""Branch reconstruction and the INCLUSIVE peak mass.

Catalogue facts used (subhalo-finder outputs, read-only):
  * every subhalo of snapshot k has the full id  k * ID_STRIDE + (row index in that snapshot);
  * tree.csv has one row per subhalo (``subhalo_id`` = full id) with the full id of its descendant (``desc_id``, possibly
    more than one snapshot later, negative if none) and ``is_main_progenitor`` (1 if the row is
    THE main progenitor of that descendant);
  * a branch is a maximal chain of main-progenitor links and is named by the full id of its last
    member (``branch_id`` of branches_a1.000.csv).

Mass definitions per (snapshot, subhalo):
  exclusive  m_excl = SUBFIND bound mass of the subhalo itself (substructure removed);
  inclusive  m_incl = sum of the bound masses of ALL subhaloes of its FoF group (the central plus
             every satellite) if the subhalo is the central of the group, else m_excl.
             The finder has one level of hierarchy only, so a satellite has no sub-subhaloes and
             its inclusive and exclusive masses coincide.

Peak masses along a branch:
  m_peak_excl = max over the branch of m_excl                       (= m_peak of the catalogue)
  m_peak_incl = max( m_peak_excl,
                     max of m_incl over the snapshots BEFORE the branch is first a satellite )
  Restricting the inclusive maximum to the pre-infall part keeps a satellite that is briefly
  relabelled "central" of its host (a central/satellite swap) from inheriting the whole bound
  mass of the host.  Swaps that happen in the very snapshot of first contact cannot be undone
  from the catalogues; ``swap_suspect`` flags branches whose inclusive peak exceeds 3x the
  exclusive one.
"""
import numpy as np

ID_STRIDE = 100_000_000


def branch_of_rows(full_id, desc_id, is_main):
    """Branch id (full id of the last member of the chain) of every tree row.

    full_id, desc_id: int64 arrays; desc_id < 0 (or absent from full_id) means no descendant.
    """
    full_id = np.asarray(full_id, np.int64)
    desc_id = np.asarray(desc_id, np.int64)
    is_main = np.asarray(is_main, bool)
    order = np.argsort(full_id, kind="stable")
    sid = full_id[order]
    pos = np.searchsorted(sid, desc_id)
    pos[pos >= len(sid)] = 0
    has = (desc_id >= 0) & (sid[pos] == desc_id) & is_main
    desc_row = np.where(has, order[pos], -1)
    branch = full_id.copy()
    snap = full_id // ID_STRIDE
    # descendants always live in later snapshots: sweep from the last snapshot to the first
    for k in np.unique(snap)[::-1]:
        rows = np.where((snap == k) & has)[0]
        branch[rows] = branch[desc_row[rows]]
    return branch


def inclusive_rows(snap, host_id, is_central, mass):
    """m_incl per catalogue row: group sum of bound mass for centrals, own mass for satellites."""
    snap = np.asarray(snap, np.int64)
    host_id = np.asarray(host_id, np.int64)
    mass = np.asarray(mass, float)
    key = snap * (int(host_id.max()) + 2) + host_id
    uk, inv = np.unique(key, return_inverse=True)
    gsum = np.bincount(inv, weights=mass, minlength=len(uk))
    return np.where(np.asarray(is_central, bool), gsum[inv], mass)


def branch_peaks(branch, snap, is_central, m_excl, m_incl):
    """Aggregate rows to branches.

    Returns a dict of arrays over the unique branch ids:
      id, m_peak_excl, m_peak_incl, first_sat_snap (-1 if never a satellite), n_rows, swap_suspect
    """
    branch = np.asarray(branch, np.int64)
    snap = np.asarray(snap, np.int64)
    cen = np.asarray(is_central, bool)
    m_excl = np.asarray(m_excl, float)
    m_incl = np.asarray(m_incl, float)
    ub, inv = np.unique(branch, return_inverse=True)
    n = len(ub)
    pk_e = np.zeros(n)
    np.maximum.at(pk_e, inv, m_excl)
    big = np.iinfo(np.int64).max
    fs = np.full(n, big)
    np.minimum.at(fs, inv[~cen], snap[~cen])
    pre = snap < fs[inv]
    pk_i = np.zeros(n)
    np.maximum.at(pk_i, inv[pre], m_incl[pre])
    pk_i = np.maximum(pk_i, pk_e)
    return dict(id=ub, m_peak_excl=pk_e, m_peak_incl=pk_i, first_sat_snap=np.where(fs == big, -1, fs),
                n_rows=np.bincount(inv, minlength=n), swap_suspect=pk_i > 3.0 * pk_e)
