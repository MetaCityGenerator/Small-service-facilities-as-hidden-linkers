"""
Step s10 - local diversity along streets. Given what a street contains, does the
order of its sites change how many kinds of function one meets within a few steps?

For every street (sites: POIs within R m merged, as s04) and window length r (in sites):
  D(r)  mean Shannon entropy (bits) of the labels in the n - r + 1 windows of r consecutive
        sites on the street: local diversity. For r = 2 it is the share of neighbouring
        sites with different labels; for r = n it is the whole-street entropy.
  K(r)  mean number of different labels in a window: the functions one meets within r sites.
Exact expectations (hypergeometric; Supplementary Note) when labels are shuffled
  within the street (N2): same composition, so the whole-street entropy does not change;
  across the city (N1): every window is a random draw of r labels from the city's sites.
Order effect = observed - E_N2; composition effect = E_N2 - E_N1; total = observed - E_N1.
Windows are equally weighted within a street and streets equally within a city. The common
sample is the streets with >= 10 sites (all r); 'all' uses every street with >= r sites.
N2 shuffles (--reps) give the standard deviation of the city mean under N2 (for z).

Per city: <out>/R<R>/<city>/local_diversity.csv. Aggregate: _local_diversity.csv, _report.txt.

Usage  python code/s10_local_diversity.py --all [--time-limit 170]
       python code/s10_local_diversity.py --aggregate
"""
import argparse
import os
import sys
import time
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seqlib as sq  # noqa: E402
from regions import REGION  # noqa: E402

RS = (2, 3, 5, 7, 10)
COMMON_N = 10


def log_factorials(n):
    return np.r_[0.0, np.cumsum(np.log(np.arange(1, n + 1, dtype=float)))]


def log_comb(lf, a, b):
    """log C(a, b), -inf where b < 0 or b > a."""
    a, b = np.asarray(a), np.asarray(b)
    ok = (b >= 0) & (b <= a)
    out = np.full(np.broadcast(a, b).shape, -np.inf)
    aa, bb = np.broadcast_arrays(a, b)
    out[ok] = lf[aa[ok]] - lf[bb[ok]] - lf[aa[ok] - bb[ok]]
    return out


def expected_terms(lf, n, m, r):
    """For c-labels with m of n sites: expected contribution to the window entropy and
    probability that a window of r sites contains the label (hypergeometric)."""
    n, m = np.asarray(n, int), np.asarray(m, int)
    ent = np.zeros(len(n))
    for k in range(1, r + 1):
        lp = log_comb(lf, m, k) + log_comb(lf, n - m, r - k) - log_comb(lf, n, r)
        p = np.where(np.isfinite(lp), np.exp(lp), 0.0)
        ent -= p * (k / r) * np.log2(k / r)
    absent = log_comb(lf, n - m, r) - log_comb(lf, n, r)
    present = 1 - np.where(np.isfinite(absent), np.exp(absent), 0.0)
    return ent, present


def window_stats(lab, cid, r):
    """Entropy and number of labels of every window of r consecutive sites on one street.
    Returns (street of each window, entropy, labels)."""
    m = len(lab) - r + 1
    if m <= 0:
        return np.array([], int), np.array([]), np.array([])
    idx = np.flatnonzero(cid[:m] == cid[r - 1:])
    W = np.sort(np.lib.stride_tricks.sliding_window_view(lab, r)[idx], axis=1)
    j = np.arange(r)
    new = np.ones(W.shape, bool)
    new[:, 1:] = W[:, 1:] != W[:, :-1]
    last = np.ones(W.shape, bool)
    last[:, :-1] = W[:, 1:] != W[:, :-1]
    start = np.maximum.accumulate(np.where(new, j, 0), axis=1)
    end = np.flip(np.minimum.accumulate(np.flip(np.where(last, j, r), axis=1), axis=1), axis=1)
    H = np.log2(r) - np.log2(end - start + 1).sum(axis=1) / r
    return cid[idx], H, new.sum(axis=1).astype(float)


def street_means(lab, cid, n_st, r):
    w, H, K = window_stats(lab, cid, r)
    cnt = np.bincount(w, minlength=n_st)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (np.bincount(w, weights=H, minlength=n_st) / cnt,
                np.bincount(w, weights=K, minlength=n_st) / cnt)


def analyse_level(S, label, lf, rng, reps):
    lab = sq.codes(S[label].values)[0]
    cid = S.cid.values.astype(np.int64)
    n_st = int(cid.max()) + 1
    n = np.bincount(cid, minlength=n_st)
    # whole-street composition
    pair = pd.DataFrame({"cid": cid, "lab": lab}).groupby(["cid", "lab"]).size().rename("m").reset_index()
    pair["n"] = n[pair.cid.values]
    p = pair.m / pair.n
    hcomp = np.bincount(pair.cid, weights=-(p * np.log2(p)).values, minlength=n_st)
    city = np.bincount(lab)
    N = len(lab)
    rows = []
    for r in RS:
        Dobs, Kobs = street_means(lab, cid, n_st, r)
        ok_pairs = pair.n.values >= r
        ent, pres = expected_terms(lf, pair.n.values[ok_pairs], pair.m.values[ok_pairs], r)
        cs = pair.cid.values[ok_pairs]
        D2 = np.bincount(cs, weights=ent, minlength=n_st)
        K2 = np.bincount(cs, weights=pres, minlength=n_st)
        e1, p1 = expected_terms(lf, np.full(len(city), N), city, r)
        D1, K1 = e1.sum(), p1.sum()
        # N2 shuffles: city mean of D and K per sample
        shuf = []
        for _ in range(reps):
            ds, ks = street_means(sq.shuffle_street(lab, cid, rng), cid, n_st, r)
            shuf.append((ds, ks))
        for sample, keep in (("common", n >= COMMON_N), ("all", n >= r)):
            if keep.sum() == 0:
                continue
            sd_d = np.std([np.nanmean(d[keep]) for d, _ in shuf]) if reps else np.nan
            sd_k = np.std([np.nanmean(k[keep]) for _, k in shuf]) if reps else np.nan
            rows.append({"r": r, "sample": sample, "streets": int(keep.sum()),
                         "H_street": float(hcomp[keep].mean()),
                         "D_obs": float(np.nanmean(Dobs[keep])), "D_N2": float(D2[keep].mean()),
                         "D_N1": float(D1), "D_sd_N2": float(sd_d),
                         "K_obs": float(np.nanmean(Kobs[keep])), "K_N2": float(K2[keep].mean()),
                         "K_N1": float(K1), "K_sd_N2": float(sd_k),
                         "D_shuffle_mean": float(np.mean([np.nanmean(d[keep]) for d, _ in shuf]))
                         if reps else np.nan})
    return rows


def analyse_city(city, a):
    out_dir = os.path.join(a.out, f"R{a.R:g}", city)
    out = os.path.join(out_dir, "local_diversity.csv")
    if os.path.exists(out) and not a.overwrite:
        return
    t0 = time.time()
    rng = np.random.default_rng([a.seed, zlib.crc32(city.encode())])
    po = sq.load_pois(os.path.join(a.chains, a.config), city)
    _, S = sq.make_sites(po, a.R)
    lf = log_factorials(len(S) + 1)
    rows = []
    for level in ("l2", "l1"):
        for row in analyse_level(S, level, lf, rng, a.reps):
            rows.append({"city": city, "level": level, **row})
    D = pd.DataFrame(rows)
    D["dD_order"] = D.D_obs - D.D_N2
    D["dD_comp"] = D.D_N2 - D.D_N1
    D["z_D"] = D.dD_order / D.D_sd_N2
    D["dK_order"] = D.K_obs - D.K_N2
    D["dK_comp"] = D.K_N2 - D.K_N1
    D["z_K"] = D.dK_order / D.K_sd_N2
    os.makedirs(out_dir, exist_ok=True)
    D.to_csv(out, index=False)
    c = D[(D.level == "l2") & (D["sample"] == "common") & (D.r == 5)]
    if len(c):
        c = c.iloc[0]
        print(f"{city}: L2 r=5 D obs {c.D_obs:.3f}, N2 {c.D_N2:.3f}, N1 {c.D_N1:.3f} (z {c.z_D:+.1f}) |"
              f" {time.time() - t0:.0f} s", flush=True)


def aggregate(a):
    root = os.path.join(a.out, f"R{a.R:g}")
    fs = [os.path.join(root, c, "local_diversity.csv") for c in sorted(os.listdir(root))
          if os.path.exists(os.path.join(root, c, "local_diversity.csv"))]
    D = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    D["share_order"] = np.where(np.sign(D.dD_order) == np.sign(D.dD_order + D.dD_comp),
                                D.dD_order / (D.dD_order + D.dD_comp), np.nan)
    g = D.groupby(["level", "sample", "r"])
    T = g.agg(cities=("city", "nunique"), streets=("streets", "median"), H_street=("H_street", "median"),
              D_obs=("D_obs", "median"), D_N2=("D_N2", "median"), D_N1=("D_N1", "median"),
              dD_order=("dD_order", "median"), dD_comp=("dD_comp", "median"),
              share_order=("share_order", "median"),
              D_lt_N2=("dD_order", lambda v: int((v < 0).sum())), z_lt2=("z_D", lambda z: int((z < -2).sum())),
              z_gt2=("z_D", lambda z: int((z > 2).sum())),
              K_obs=("K_obs", "median"), K_N2=("K_N2", "median"), K_N1=("K_N1", "median"),
              dK_order=("dK_order", "median"), Kz_lt2=("z_K", lambda z: int((z < -2).sum()))).reset_index()
    T.to_csv(os.path.join(root, "_local_diversity.csv"), index=False)
    lines = [f"{D.city.nunique()} cities, sites R = {a.R:g} m; medians across cities"]
    for (lev, smp), t in T.groupby(["level", "sample"]):
        lines.append(f"\n[{lev}, {smp} sample]")
        for _, r in t.iterrows():
            lines.append(f"  r={r.r:>2}: D obs {r.D_obs:.3f} | N2 {r.D_N2:.3f} | N1 {r.D_N1:.3f} | order "
                         f"{r.dD_order:+.3f}, composition {r.dD_comp:+.3f}, order share {r.share_order:.2f} | "
                         f"obs < N2 in {r.D_lt_N2}/{r.cities} (z<-2 {r.z_lt2}, z>2 {r.z_gt2}) | K obs "
                         f"{r.K_obs:.2f} vs N2 {r.K_N2:.2f} vs N1 {r.K_N1:.2f}")
    rep = "\n".join(lines)
    open(os.path.join(root, "_report.txt"), "w", encoding="utf-8").write(rep)
    print(rep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cities", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--chains", default="data/output/revision/chains")
    ap.add_argument("--config", default="main")
    ap.add_argument("--out", default="data/output/revision/local_diversity")
    ap.add_argument("--R", type=float, default=3.0)
    ap.add_argument("--reps", type=int, default=10, help="N2 shuffles for the city-level z")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--time-limit", dest="time_limit", type=float, default=None)
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a)
        return
    root = os.path.join(a.chains, a.config)
    cities = a.cities or (sorted(c for c in os.listdir(root) if c in REGION) if a.all else [])
    if not cities:
        sys.exit("Give city names, --all or --aggregate")
    t0 = time.time()
    for c in cities:
        if a.time_limit and time.time() - t0 > a.time_limit:
            print("time limit reached; run again to continue", flush=True)
            break
        try:
            analyse_city(c, a)
        except Exception as e:
            print(f"FAILED {c}: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
