"""
Shared functions for the sequence analyses (revision steps s04-s07).

A street is one Overture road segment. Its POIs are ordered by their position along the
segment (s01_build_chains). POIs that sit at the same address point or building are
merged into one *site*: a new site starts when a POI lies R metres or more beyond the
first POI of the current site (R = 0 keeps every POI as its own site). A site is labelled
with its most common level-2 category (ties: the first in street order).

Null models. All of them keep every street's number of sites.
  N1  labels shuffled across the whole city: removes composition and order
  N2  labels shuffled within each street: keeps each street's composition, removes order
  N3  per-street shuffle that keeps every directed adjacent pair (Altschul & Erickson,
      1985): keeps composition and pairs, removes structure beyond pairs
  NC  constrained: every site that is part of a same-label adjacent pair stays where it
      is; all other sites are swapped among themselves within the street, never creating
      a new same-label pair. Keeps composition and like-with-like adjacency exactly,
      removes which *different* labels sit next to each other.
"""
import os

import numpy as np
import pandas as pd

P_HASH = np.uint64(1000003)
# level-1 domains of consumer-facing commerce, 2026 taxonomy and pre-2026 names
COMMERCIAL_L1 = {"shopping", "food_and_drink", "retail", "eat_and_drink"}


# ----------------------------------------------------------------------------- loading
def load_pois(chains_dir, city, drop=None, min_conf=None):
    """POIs of one city in street order, with metric position x along the street.

    drop: None | 'l2_is_l1' (drop POIs whose level-2 label is just the level-1 domain)
          | 'generic_leaf' (drop POIs whose leaf category equals their level-2 label)
    """
    d = os.path.join(chains_dir, city)
    po = pd.read_parquet(os.path.join(d, f"{city}_pois.parquet"))
    sl = pd.read_parquet(os.path.join(d, f"{city}_chains.parquet"),
                         columns=["street_id", "street_length_m"])
    po = po.merge(sl, on="street_id", how="inner")
    po = po[po.l2.notna() & po.l1.notna()]
    if drop == "l2_is_l1":
        po = po[po.l2 != po.l1]
    elif drop == "generic_leaf":
        po = po[po.category != po.l2]
    if min_conf is not None and "confidence" in po.columns:
        po = po[po.confidence >= min_conf]
    po = po.sort_values(["street_id", "pos", "poi_id"], kind="mergesort").reset_index(drop=True)
    po["x"] = po.pos.values * po.street_length_m.values
    po["cid"] = pd.factorize(po.street_id)[0].astype(np.int64)      # increasing along rows
    return po


def make_sites(po, R):
    """Merge POIs into sites. Returns (site index of every POI, site table)."""
    cid = po.cid.values
    x = po.x.values
    n = len(po)
    if R <= 0:
        site = np.arange(n, dtype=np.int64)
    else:
        site = np.empty(n, np.int64)
        s, start_x, prev = -1, 0.0, -1
        for i in range(n):
            ci, xi = cid[i], x[i]
            if ci != prev or xi - start_x >= R:
                s += 1
                start_x, prev = xi, ci
            site[i] = s
    ns = int(site.max()) + 1 if n else 0
    df = pd.DataFrame({"site": site, "l2": po.l2.values, "i": np.arange(n)})
    g = (df.groupby(["site", "l2"]).agg(k=("i", "size"), first=("i", "min")).reset_index()
           .sort_values(["site", "k", "first"], ascending=[True, False, True])
           .drop_duplicates("site").set_index("site"))
    l1_of = po.groupby("l2").l1.agg(lambda v: v.value_counts().index[0])
    first_poi = np.r_[True, site[1:] != site[:-1]]
    sites = pd.DataFrame({
        "cid": cid[first_poi],
        "street_id": po.street_id.values[first_poi],
        "l2": g.l2.reindex(range(ns)).values,
        "n_pois": np.bincount(site, minlength=ns),
        "x": np.bincount(site, weights=x, minlength=ns) / np.maximum(np.bincount(site, minlength=ns), 1),
    })
    sites["l1"] = sites.l2.map(l1_of).values
    sites["commercial"] = sites.l1.isin(COMMERCIAL_L1).values
    return site, sites


def codes(values):
    c, cats = pd.factorize(values)
    return c.astype(np.int64), np.asarray(cats)


# ----------------------------------------------------------------------------- null models
def shuffle_city(lab, rng):
    return rng.permutation(lab)


def shuffle_street(lab, cid, rng):
    return lab[np.lexsort((rng.random(len(lab)), cid))]


def _doublet_one(seq, rng):
    n = len(seq)
    if n <= 3:
        return seq
    first, last = seq[0], seq[-1]
    out = {}
    for u, v in zip(seq[:-1], seq[1:]):
        out.setdefault(u, []).append(v)
    in_tree, nxt = {last}, {}
    for v in out:                                   # Wilson: random arborescence -> last
        u = v
        while u not in in_tree:
            succ = out[u]
            nxt[u] = succ[int(rng.integers(len(succ)))]
            u = nxt[u]
        u = v
        while u not in in_tree:
            in_tree.add(u)
            u = nxt[u]
    lists = {}
    for v, succ in out.items():
        s = list(succ)
        if v != last:
            s.remove(nxt[v])
            rng.shuffle(s)
            s.append(nxt[v])
        else:
            rng.shuffle(s)
        lists[v] = s
    res, ptr, u = [first], dict.fromkeys(lists, 0), first
    for _ in range(n - 1):
        v = lists[u][ptr[u]]
        ptr[u] += 1
        res.append(v)
        u = v
    return res


def shuffle_doublet(lab, cid, rng):
    """N3: per street, a random sequence with the same directed adjacent pairs."""
    n_s = np.bincount(cid)
    start = np.r_[0, np.cumsum(n_s)[:-1]]
    out = lab.copy()
    for s in np.flatnonzero(n_s >= 4):
        a, b = start[s], start[s] + n_s[s]
        out[a:b] = _doublet_one(lab[a:b].tolist(), rng)
    return out


def shuffle_constrained(lab, cid, rng, sweeps=30):
    """NC: keep every same-label adjacent pair in place; swap the other sites within the
    street (Metropolis-style proposals) without creating a new same-label pair."""
    lab = lab.copy()
    N = len(lab)
    if N < 2:
        return lab
    same = (lab[1:] == lab[:-1]) & (cid[1:] == cid[:-1])
    fixed = np.r_[False, same] | np.r_[same, False]
    free = np.flatnonzero(~fixed)
    fc = cid[free]
    S = int(cid.max()) + 1
    n_free = np.bincount(fc, minlength=S)
    fstart = np.r_[0, np.cumsum(n_free)[:-1]]
    streets = np.flatnonzero(n_free >= 2)
    if not len(streets):
        return lab
    budget = sweeps * n_free[streets]
    for t in range(int(budget.max())):
        act = streets[budget > t]
        a = free[fstart[act] + rng.integers(0, n_free[act])]
        b = free[fstart[act] + rng.integers(0, n_free[act])]
        la, lb = lab[a], lab[b]
        ok = la != lb
        for p, new, other in ((a, lb, b), (b, la, a)):
            left, right = np.maximum(p - 1, 0), np.minimum(p + 1, N - 1)
            ok &= ~((p - 1 >= 0) & (cid[left] == cid[p]) & (left != other) & (lab[left] == new))
            ok &= ~((p + 1 < N) & (cid[right] == cid[p]) & (right != other) & (lab[right] == new))
        aa, bb = a[ok], b[ok]
        lab[aa], lab[bb] = lab[bb], lab[aa]
    return lab


# ----------------------------------------------------------------------------- statistics
def adjacent(lab, cid, step=1):
    m = cid[:-step] == cid[step:]
    return lab[:-step][m], lab[step:][m]


def mutual_info(a, b, K):
    """Mutual information (bits) of the symmetric joint distribution of neighbour labels."""
    if not len(a):
        return np.nan
    C = np.bincount(a * K + b, minlength=K * K).reshape(K, K).astype(float)
    C = C + C.T
    P = C / C.sum()
    p = P.sum(1)
    nz = P > 0
    return float((P[nz] * np.log2(P[nz] / np.outer(p, p)[nz])).sum())


def same_adjacent(lab, cid):
    a, b = adjacent(lab, cid)
    return float((a == b).sum()), len(a)


def expected_same_N2(lab, cid):
    """Exact expected number of same-label adjacent pairs under N2."""
    k = pd.DataFrame({"s": cid, "c": lab}).groupby(["s", "c"]).size()
    n = k.groupby(level=0).sum()
    return float(((k * (k - 1)).groupby(level=0).sum() / n).sum())


def expected_same_N1(lab, cid):
    _, npairs = same_adjacent(lab, cid)
    cnt = np.bincount(lab).astype(float)
    N = cnt.sum()
    return float(npairs * (cnt * (cnt - 1)).sum() / (N * (N - 1)))


def pair_counts(lab, cid, K):
    """Unordered adjacent pairs: U[a,b] (a != b, symmetric) and U[a,a] counted once."""
    a, b = adjacent(lab, cid)
    C = np.bincount(a * K + b, minlength=K * K).reshape(K, K)
    U = C + C.T
    U[np.diag_indices(K)] = np.diag(C)
    return U


def pair_expect_N2(lab, cid, K):
    """Exact N2 expectation of pair_counts."""
    S = int(cid.max()) + 1
    n_s = np.bincount(cid, minlength=S).astype(float)
    V = np.zeros((S, K), np.float32)
    np.add.at(V, (cid, lab), 1)
    inv = (1.0 / np.maximum(n_s, 1)).astype(np.float32)
    E = ((V.T * inv) @ V - np.diag(V.T @ inv)).astype(float)
    U = 2 * E
    U[np.diag_indices(K)] = np.diag(E)
    return U


def runs_share(lab, cid, min_run=3, min_sites=3):
    """Share of streets with >= min_sites sites that hold a run of >= min_run equal labels."""
    new = np.r_[True, (cid[1:] != cid[:-1]) | (lab[1:] != lab[:-1])]
    lens = np.bincount(np.cumsum(new) - 1)
    n_s = np.bincount(cid)
    has = np.zeros(len(n_s), bool)
    has[cid[new][lens >= min_run]] = True
    el = n_s >= min_sites
    return float(has[el].mean()) if el.any() else np.nan


def repeated_streets(lab, cid, L):
    """Number of streets holding an L-sequence of labels that also occurs on another street."""
    m = len(lab) - L + 1
    if m <= 0:
        return 0
    s = lab.astype(np.uint64) + np.uint64(1)
    h = np.zeros(m, np.uint64)
    for j in range(L):
        h = h * P_HASH + s[j:j + m]
    idx = np.flatnonzero(cid[:m] == cid[L - 1:])
    hv, cv = h[idx], cid[idx]
    o = np.lexsort((cv, hv))
    hv, cv = hv[o], cv[o]
    keep = np.r_[True, (hv[1:] != hv[:-1]) | (cv[1:] != cv[:-1])]
    hv, cv = hv[keep], cv[keep]
    _, inv, cnt = np.unique(hv, return_inverse=True, return_counts=True)
    return int(len(np.unique(cv[cnt[inv] >= 2])))


def position_types(lab2, dom, cid, K):
    """Interior sites by the level-1 domains of left (L), own (C) and right (R) neighbour:
    0 inside (L=C=R), 1 edge (one of L, R equals C), 2 insert (L=R!=C), 3 connector
    (L!=R, both != C). Returns a K x 4 count matrix by level-2 label."""
    i = np.flatnonzero((cid[1:-1] == cid[:-2]) & (cid[1:-1] == cid[2:])) + 1
    L, C, R = dom[i - 1], dom[i], dom[i + 1]
    t = np.where((L == C) & (R == C), 0,
                 np.where((L == C) ^ (R == C), 1, np.where(L == R, 2, 3)))
    return np.bincount(lab2[i] * 4 + t, minlength=K * 4).reshape(K, 4).astype(float)


def ols_hc1(y, X):
    """OLS with HC1 robust standard errors (X includes the intercept column)."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    meat = (X * e[:, None] ** 2).T @ X
    V = XtX_inv @ meat @ XtX_inv * n / max(n - k, 1)
    se = np.sqrt(np.diag(V))
    return beta, se
