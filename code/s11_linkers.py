"""
Step s11 - what sits on both sides of small service facilities: are they linkers?

For every interior site X (a left and a right neighbour on the same street; sites are POIs
within R m merged, as s04) we look at the level-1 domains of its two neighbours, dL and dR.
  joins      dL != dR: X sits between two different functions
  bridge     dL != dR and both differ from X's own domain (A - X - B)
  seg_join   the two sides are segments: the two sites on the left share a domain, the two
             on the right share a domain, and the two domains differ (A A X B B or A A X B B
             with X belonging to A or B)
  seg_bridge seg_join and X belongs to neither side (A A X B B, X not A, not B)
Null models:
  N2  labels shuffled within each street (composition kept). Tests whether X is placed
      between different functions more often than its street's mix implies.
  N3  every street's directed neighbouring pairs kept (random Eulerian path,
      seqlib.shuffle_doublet). X keeps all its left and right neighbours as pairs; only the
      combination of the two sides changes. Excess over N3 means X joins *different* sides
      more often than its pairwise neighbours imply: a property of the triplet, not of pairs.
Flank pairs: for every centre label, counts of the unordered pair {dL, dR}, observed and
under both null models (which combinations a facility links).

Per city (<out>/R<R>/<city>/): linkers.csv, flank_pairs.csv. Aggregate: _linkers_labels.csv,
_linkers_groups.csv, _flank_pairs.csv, _report.txt.

Usage  python code/s11_linkers.py --all [--time-limit 170]
       python code/s11_linkers.py --aggregate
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

GROUPS = {
    "everyday commerce": ["convenience_store", "food_and_beverage_store", "casual_eatery",
                          "non_alcoholic_beverage_venue"],
    "personal services": ["personal_or_beauty_service", "laundry_service", "technical_service"],
    "small public services": ["social_or_community_service", "civic_organization", "government_office",
                              "public_facility", "public_safety_service", "place_of_learning",
                              "educational_service", "library", "outpatient_care_facility",
                              "place_of_worship", "religious_organization"],
    "original catalysts": ["professional_service", "real_estate_service", "financial_service",
                           "fashion_and_apparel_store", "restaurant"],
}
MEASURES = ["joins", "bridge", "seg_join", "seg_bridge"]


def centre_positions(cid):
    """Interior sites (both neighbours on the street) and those with two sites on each side."""
    N = len(cid)
    i = np.flatnonzero((cid[:-2] == cid[1:-1]) & (cid[1:-1] == cid[2:])) + 1
    ok5 = (i >= 2) & (i + 2 <= N - 1)
    ok5[ok5] = (cid[i[ok5] - 2] == cid[i[ok5]]) & (cid[i[ok5] + 2] == cid[i[ok5]])
    return i, ok5


def flank_counts(lab, dom_of, i, ok5, K, Kd):
    dom = dom_of[lab]
    x, dl, dr, dx = lab[i], dom[i - 1], dom[i + 1], dom[i]
    joins = dl != dr
    bridge = joins & (dl != dx) & (dr != dx)
    seg = np.zeros(len(i), bool)
    j = np.flatnonzero(ok5)
    seg[j] = (dom[i[j] - 2] == dl[j]) & (dom[i[j] + 2] == dr[j]) & joins[j]
    segb = seg & (dl != dx) & (dr != dx)
    out = {"n": np.bincount(x, minlength=K).astype(float),
           "n5": np.bincount(x[ok5], minlength=K).astype(float)}
    for name, v in (("joins", joins), ("bridge", bridge), ("seg_join", seg), ("seg_bridge", segb)):
        out[name] = np.bincount(x, weights=v.astype(float), minlength=K)
    lo, hi = np.minimum(dl, dr), np.maximum(dl, dr)
    out["pairs"] = np.bincount((x * Kd + lo) * Kd + hi, minlength=K * Kd * Kd).astype(float)
    return out


def analyse_city(city, a):
    out_dir = os.path.join(a.out, f"R{a.R:g}", city)
    if os.path.exists(os.path.join(out_dir, "linkers.csv")) and not a.overwrite:
        return
    t0 = time.time()
    rng = np.random.default_rng([a.seed, zlib.crc32(city.encode())])
    po = sq.load_pois(os.path.join(a.chains, a.config), city)
    _, S = sq.make_sites(po, a.R)
    cid = S.cid.values.astype(np.int64)
    lab, cats = sq.codes(S.l2.values)
    K = len(cats)
    l1_of = S.groupby("l2").l1.first().reindex(cats).values
    dom_of, doms = sq.codes(l1_of)
    Kd = len(doms)
    i, ok5 = centre_positions(cid)
    obs = flank_counts(lab, dom_of, i, ok5, K, Kd)
    sims = {}
    for name, fn, reps in (("N2", lambda x: sq.shuffle_street(x, cid, rng), a.reps),
                           ("N3", lambda x: sq.shuffle_doublet(x, cid, rng), a.reps_n3)):
        runs = [flank_counts(fn(lab), dom_of, i, ok5, K, Kd) for _ in range(reps)]
        sims[name] = {k: (np.mean([r[k] for r in runs], axis=0), np.var([r[k] for r in runs], axis=0, ddof=1))
                      for k in obs}
    rows = []
    for k in range(K):
        if obs["n"][k] == 0:
            continue
        r = {"city": city, "label": cats[k], "domain": doms[dom_of[k]], "n": obs["n"][k], "n5": obs["n5"][k]}
        for m in MEASURES:
            r[m] = obs[m][k]
            for nm in ("N2", "N3"):
                r[f"{m}_{nm}"] = sims[nm][m][0][k]
                r[f"{m}_{nm}_V"] = sims[nm][m][1][k]
        rows.append(r)
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "linkers.csv"), index=False)
    # flank pairs (unordered domain pair on the two sides) for every centre label
    idx = np.flatnonzero(obs["pairs"] > 0)
    x, rem = np.divmod(idx, Kd * Kd)
    lo, hi = np.divmod(rem, Kd)
    fp = pd.DataFrame({"city": city, "label": cats[x], "left": doms[lo], "right": doms[hi],
                       "obs": obs["pairs"][idx], "N2": sims["N2"]["pairs"][0][idx],
                       "N3": sims["N3"]["pairs"][0][idx], "N3_V": sims["N3"]["pairs"][1][idx],
                       "N2_V": sims["N2"]["pairs"][1][idx]})
    fp.to_csv(os.path.join(out_dir, "flank_pairs.csv"), index=False)
    tot = {m: obs[m].sum() for m in ("n",) + tuple(MEASURES)}
    print(f"{city}: {int(tot['n']):,} interior sites; joins {tot['joins'] / tot['n']:.3f} (N2 "
          f"{sims['N2']['joins'][0].sum() / tot['n']:.3f}, N3 {sims['N3']['joins'][0].sum() / tot['n']:.3f})"
          f" | {time.time() - t0:.0f} s", flush=True)


def ratio_table(D, by, min_n):
    """Pooled and per-city ratios of every measure to N2 and N3."""
    rows = []
    for m in MEASURES:
        for nm in ("N2", "N3"):
            d = D.copy()
            d["ratio"] = d[m] / d[f"{m}_{nm}"].replace(0, np.nan)
            d["z"] = (d[m] - d[f"{m}_{nm}"]) / np.sqrt(d[f"{m}_{nm}_V"].replace(0, np.nan))
            d = d[d.n >= min_n]
            g = d.groupby(by)
            t = g.agg(cities=("city", "nunique"), n=("n", "sum"), obs=(m, "sum"), E=(f"{m}_{nm}", "sum"),
                      median_ratio=("ratio", "median"), above=("ratio", lambda r: float((r > 1).mean())),
                      z_gt2=("z", lambda z: int((z > 2).sum())), z_lt2=("z", lambda z: int((z < -2).sum())))
            t["share_obs"] = t.obs / t.n
            t["share_null"] = t.E / t.n
            t["pooled_ratio"] = t.obs / t.E
            t.insert(0, "measure", m)
            t.insert(1, "null", nm)
            rows.append(t.reset_index())
    return pd.concat(rows, ignore_index=True)


def aggregate(a):
    root = os.path.join(a.out, f"R{a.R:g}")
    cities = sorted(c for c in os.listdir(root) if os.path.exists(os.path.join(root, c, "linkers.csv")))
    D = pd.concat([pd.read_csv(os.path.join(root, c, "linkers.csv")) for c in cities], ignore_index=True)
    group_of = {lab: g for g, labs in GROUPS.items() for lab in labs}
    D["group"] = D.label.map(group_of).fillna("other labels")
    L = ratio_table(D, ["label", "group"], a.min_n)
    L.to_csv(os.path.join(root, "_linkers_labels.csv"), index=False)
    num = [c for c in D.columns if c not in ("city", "label", "domain", "group")]
    G = D.groupby(["city", "group"])[num].sum().reset_index()
    A = D.groupby("city")[num].sum().reset_index().assign(group="all sites")
    TG = ratio_table(pd.concat([G, A], ignore_index=True), ["group"], a.min_n)
    TG.to_csv(os.path.join(root, "_linkers_groups.csv"), index=False)
    # flank pairs pooled across cities, for the labels in the groups
    F = pd.concat([pd.read_csv(os.path.join(root, c, "flank_pairs.csv")) for c in cities], ignore_index=True)
    F = F[F.label.isin(group_of)].copy()
    sw = (F.left > F.right).values                    # one reading of every unordered flank pair
    F.loc[sw, ["left", "right"]] = F.loc[sw, ["right", "left"]].values
    F = F.groupby(["city", "label", "left", "right"], as_index=False)[["obs", "N2", "N3", "N3_V", "N2_V"]].sum()
    F["ratio_N3"] = F.obs / F.N3.replace(0, np.nan)
    F["ratio_N2"] = F.obs / F.N2.replace(0, np.nan)
    FP = F.groupby(["label", "left", "right"]).agg(
        cities=("city", "nunique"), obs=("obs", "sum"), N2=("N2", "sum"), N3=("N3", "sum"), N3_V=("N3_V", "sum"),
        above_N3=("ratio_N3", lambda r: float((r > 1).mean())),
        above_N2=("ratio_N2", lambda r: float((r > 1).mean()))).reset_index()
    FP["pooled_N3"] = FP.obs / FP.N3
    FP["pooled_N2"] = FP.obs / FP.N2
    FP["z_N3"] = (FP.obs - FP.N3) / np.sqrt(FP.N3_V.replace(0, np.nan))
    FP["group"] = FP.label.map(group_of)
    FP.to_csv(os.path.join(root, "_flank_pairs.csv"), index=False)
    lines = [f"{len(cities)} cities, sites R = {a.R:g} m. Share of interior sites in each position, observed vs"
             f" null; pooled ratio; cities with ratio > 1; cities with z > 2 / z < -2"]
    for nm in ("N2", "N3"):
        lines.append(f"\n== against {nm}")
        for m in MEASURES:
            t = TG[(TG.measure == m) & (TG.null == nm)].set_index("group")
            lines.append(f"  {m}:")
            for g in list(GROUPS) + ["other labels", "all sites"]:
                if g in t.index:
                    r = t.loc[g]
                    lines.append(f"    {g:24s} obs {r.share_obs:.3f} vs {r.share_null:.3f}  ratio {r.pooled_ratio:.3f}"
                                 f"  above 1 in {r.above:.0%} of {int(r.cities)}  (z>2 {int(r.z_gt2)}, z<-2 {int(r.z_lt2)})")
    for nm in ("N2", "N3"):
        t = L[(L.measure == "joins") & (L.null == nm) & (L.cities >= a.min_cities)].sort_values("pooled_ratio")
        lines.append(f"\njoins vs {nm}, labels in >= {a.min_cities} cities, highest and lowest:")
        for _, r in pd.concat([t.tail(12).iloc[::-1], t.head(8)]).iterrows():
            lines.append(f"  {r.label:36s} [{r.group}] {r.pooled_ratio:.3f}  above 1 in {r.above:.0%} of {int(r.cities)}")
    fp = FP[(FP.left != FP.right) & (FP.cities >= a.min_cities) & (FP.obs >= 200)]
    lines.append(f"\nflank pairs most enriched against N3 (different domains on the two sides; >= {a.min_cities} "
                 f"cities, >= 200 observed):")
    for g in GROUPS:
        t = fp[fp.group == g].sort_values("pooled_N3", ascending=False).head(8)
        lines.append(f"  [{g}]")
        for _, r in t.iterrows():
            lines.append(f"    {r.left} - {r.label} - {r.right}: obs/N3 {r.pooled_N3:.2f} (z {r.z_N3:+.1f}), obs/N2 "
                         f"{r.pooled_N2:.2f}; above N3 in {r.above_N3:.0%} of {int(r.cities)} cities")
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
    ap.add_argument("--out", default="data/output/revision/linkers")
    ap.add_argument("--R", type=float, default=3.0)
    ap.add_argument("--reps", type=int, default=20, help="N2 shuffles")
    ap.add_argument("--reps-n3", dest="reps_n3", type=int, default=5)
    ap.add_argument("--min-n", dest="min_n", type=int, default=30,
                    help="aggregate: interior sites a city needs for a label or group to count")
    ap.add_argument("--min-cities", dest="min_cities", type=int, default=20)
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
