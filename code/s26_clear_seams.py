"""
Step s26 - exact test at clear seams: which categories hold a single site between two runs?

Step s11 counts a site as joining two functions whenever its two neighbours belong to different level-1
domains, on any street. Here the seam is required to be clear. With the six letters (F food and drink,
S shopping, B business services, P personal services, C civic, O other), a site x is a wedge of order k when
  - a run of at least k sites of one letter ends directly on its left,
  - a run of at least k sites of another letter starts directly on its right, and
  - its own letter differs from both.
Null model (exact, no simulation). The two runs are held fixed. The labels of the street's sites whose
letter is neither of the two are exchangeable over their positions, so the probability that x belongs to a
category equals the share of that category among those sites on the same street. The expected number of
wedges held by a category (or a group of categories) is the sum of these probabilities over wedges. A wedge
carries information about a category only when this probability lies strictly between 0 and 1; other wedges
are left out for that category.

Per city and order k, for the four groups of categories defined in s11 and for every level-2 category:
n (wedges that carry information), O (those held by the group or category) and E (their expectation).

Writes <out>/_groups.csv, <out>/_categories.csv and <out>/_report.txt (pooled over cities and across cities).
In the paper: Fig. 3e, Supplementary Fig. 6, Supplementary Table 23 and a column of Supplementary Table 19.

Usage  python code/s26_clear_seams.py                    every city with chains
       python code/s26_clear_seams.py london tokyo       some cities
Needs numpy, pandas and pyarrow.
"""
import argparse
import os
import sys
from math import comb

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seqlib as sq  # noqa: E402
from s11_linkers import GROUPS  # noqa: E402
from s12_beyond_pairs import L1_LETTER  # noqa: E402

GROUP_OF = {lab: g for g, labs in GROUPS.items() for lab in labs}
GNAMES = list(GROUPS) + ["other labels"]
KS = [1, 2, 3]


def run_lengths(let, cid):
    """For every site, the length of the run of its letter that ends at it (back) and that starts at it (fwd)."""
    n = len(let)
    same_prev = np.r_[False, (let[1:] == let[:-1]) & (cid[1:] == cid[:-1])]
    back = np.ones(n, np.int64)
    for i in range(1, n):
        if same_prev[i]:
            back[i] = back[i - 1] + 1
    fwd = np.ones(n, np.int64)
    for i in range(n - 2, -1, -1):
        if same_prev[i + 1]:
            fwd[i] = fwd[i + 1] + 1
    return back, fwd


def wedges(let, cid, k):
    """Sites between a run of at least k sites of one letter (left) and of another letter (right), their own
    letter differing from both. Returns the mask and the letters on the left and on the right of every site."""
    n = len(let)
    back, fwd = run_lengths(let, cid)
    inner = np.zeros(n, bool)
    inner[1:-1] = (cid[1:-1] == cid[:-2]) & (cid[1:-1] == cid[2:])
    L, R = np.r_[-1, let[:-1]], np.r_[let[1:], -1]
    run_left, run_right = np.r_[0, back[:-1]], np.r_[fwd[1:], 0]
    mask = inner & (L != R) & (run_left >= k) & (run_right >= k) & (let != L) & (let != R)
    return mask, L, R


def exact_test(cid, let, cat, names, ks=KS):
    """cid: street of every site (sites in street order); let: letter (0-5); cat: category code; names: the
    category of every code. Returns two tables: groups and categories, with n, O and E for every order k."""
    cid, let, cat = np.asarray(cid), np.asarray(let), np.asarray(cat)
    K = len(names)
    group_of_cat = np.array([GNAMES.index(GROUP_OF.get(nm, "other labels")) for nm in names])
    G = np.zeros((K, len(GNAMES)))
    G[np.arange(K), group_of_cat] = 1.0
    letter_of_cat = np.zeros(K, np.int64)
    for c in range(K):
        if (cat == c).any():
            letter_of_cat[c] = np.bincount(let[cat == c], minlength=6).argmax()
    counts = np.zeros((int(cid.max()) + 1, K))               # sites of every category on every street
    np.add.at(counts, (cid, cat), 1.0)
    g_rows, c_rows = [], []
    for k in ks:
        mask, L, R = wedges(let, cid, k)
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            continue
        E = counts[cid[idx]].copy()                          # candidates: the street's sites of other letters
        E[(letter_of_cat[None, :] == L[idx][:, None]) | (letter_of_cat[None, :] == R[idx][:, None])] = 0.0
        E = E / np.maximum(E.sum(1, keepdims=True), 1)
        O = np.zeros_like(E)
        O[np.arange(len(idx)), cat[idx]] = 1.0
        Eg, Og = E @ G, O @ G
        for g, name in enumerate(GNAMES):
            inf = (Eg[:, g] > 1e-9) & (Eg[:, g] < 1 - 1e-9)
            g_rows.append(dict(k=k, group=name, n=int(inf.sum()), O=Og[inf, g].sum(), E=Eg[inf, g].sum()))
        inf = (E > 1e-9) & (E < 1 - 1e-9)
        for c in range(K):
            if inf[:, c].any():
                c_rows.append(dict(k=k, label=names[c], n=int(inf[:, c].sum()), O=O[inf[:, c], c].sum(),
                                   E=E[inf[:, c], c].sum()))
    return pd.DataFrame(g_rows), pd.DataFrame(c_rows)


def city_run(city, chains, R):
    po = sq.load_pois(chains, city)
    _, S = sq.make_sites(po, R)
    let = S.l1.map(L1_LETTER).fillna(5).astype(np.int64).values
    cat, names = sq.codes(S.l2.values)
    Tg, Tc = exact_test(S.cid.values, let, cat, names)
    n1 = int(Tg[(Tg.k == 1)].n.max()) if len(Tg) else 0
    print(f"{city}: {len(let):,} sites; up to {n1:,} wedges carry information at k = 1", flush=True)
    return Tg.assign(city=city), Tc.assign(city=city)


def sign_p(k, n):
    """Exact two-sided sign test: k of n cities on one side."""
    if n <= 0:
        return 1.0
    k = max(k, n - k)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def report(T, C, out):
    lines = ["Exact test at clear seams: a single site between runs of at least k sites of two other letters", ""]
    P = T.groupby(["k", "group"])[["n", "O", "E"]].sum()
    P["O/E"] = P.O / P.E
    c1 = T.assign(r=T.O / T.E)
    ok = c1[c1.E >= 5]
    A = ok.groupby(["k", "group"]).agg(cities=("r", "size"), above_1=("r", lambda v: int((v > 1).sum())),
                                       median_city=("r", "median"))
    A["sign_test_p"] = [sign_p(int(a_), int(n_)) for a_, n_ in zip(A.above_1, A.cities)]
    lines.append("Groups: pooled over cities; across the cities with an expectation of at least 5")
    lines.append(P.join(A).round(4).to_string())
    for k in (1, 2):
        Ck = C[C.k == k].groupby("label")[["n", "O", "E"]].sum()
        if not len(Ck):
            continue
        Ck["O/E"] = Ck.O / Ck.E
        floor = 60 if k == 1 else 25
        Ck = Ck[Ck.E >= floor].sort_values("O/E", ascending=False)
        lines.append(f"\nCategories, k = {k} (pooled over cities; expectation of at least {floor})")
        lines.append(Ck.round(3).to_string())
    os.makedirs(out, exist_ok=True)
    cols = ["city", "k"]
    T[cols + ["group", "n", "O", "E"]].to_csv(os.path.join(out, "_groups.csv"), index=False)
    C[cols + ["label", "n", "O", "E"]].to_csv(os.path.join(out, "_categories.csv"), index=False)
    txt = "\n".join(lines)
    with open(os.path.join(out, "_report.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser(description="Exact test at clear seams (wedges between two runs).")
    ap.add_argument("cities", nargs="*", help="default: every city with chains")
    ap.add_argument("--chains", default="data/output/revision/chains/main")
    ap.add_argument("--out", default="data/output/revision/clear_seams")
    ap.add_argument("--R", type=float, default=3.0, help="radius within which places are merged into one site (m)")
    a = ap.parse_args()
    cities = a.cities or sorted(c for c in os.listdir(a.chains)
                                if os.path.exists(os.path.join(a.chains, c, f"{c}_pois.parquet")))
    Ts, Cs = zip(*[city_run(c, a.chains, a.R) for c in cities])
    report(pd.concat(Ts, ignore_index=True), pd.concat(Cs, ignore_index=True), a.out)


if __name__ == "__main__":
    main()
