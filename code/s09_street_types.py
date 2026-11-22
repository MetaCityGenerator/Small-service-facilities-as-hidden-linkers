"""
Step s09 (pilot) - street types and the order of their sites.

Question: is what kind of street a street is (a dental street, a law street, a hair street,
a restaurant street, a commercial street) carried only by what it contains, or also by
how its sites are arranged along it?

Street themes are defined from composition only, so they stay the same when the order is
shuffled within the street (N2). Sites as in s04 (POIs within R m merged).
  theme X   label (level-2 category, or leaf category with --level leaf) with >= 3 sites,
            >= 20 % of the street's sites and a location quotient (share on the street /
            share in the city) >= 3, on a street with >= 5 sites; if several labels qualify,
            the one with the highest location quotient. Generic labels (leaf = L2 or L2 = L1)
            are never themes.
  broad type commercial if shopping + food & drink >= 60 % of sites; otherwise the level-1
            domain with >= 40 % of sites; otherwise mixed (streets with >= 5 sites).

Order signatures of a theme on its street, observed vs N2 (mean and variance per street
size n and theme count c from 2,000 random placements; runs, single block and gateway also
have exact expectations, used as a check):
  runs      blocks of consecutive theme sites            (fewer than random = clustered)
  one_block all theme sites in a single block
  gateway   the first or the last site is a theme site   (the street "announces" its theme)
  endness   mean |2u - 1| of theme sites, u = position 0-1 along the street (1 = at an end)
  reveal    share of the street one passes, from the better end, before the 2nd theme site
  corner    theme sites within 15 m of a junction (Overture connectors, as s06); exact N2
            expectation c * m / n, m = sites of the street in that band
Small facilities by broad street type: corner, gateway and endness of everyday commercial
services and of small public services, observed vs exact N2 expectation. Same-category
neighbours (level 2) by broad street type, observed vs exact N2 expectation.

Per city (<out>/R<R>/<city>/): themes_l2.csv, themes_leaf.csv, types.csv, summary.json.
Aggregate (--aggregate): _themes_<level>.csv, _themes_overall.csv, _types.csv, _report.txt.

Usage
  python code/s09_street_types.py --all [--time-limit 170]
  python code/s09_street_types.py --aggregate
"""
import argparse
import json
import os
import sys
import time
import zlib
from math import comb

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seqlib as sq  # noqa: E402
from regions import REGION  # noqa: E402

SMALL_COMMERCIAL = ["convenience_store", "food_and_beverage_store", "casual_eatery",
                    "non_alcoholic_beverage_venue", "personal_or_beauty_service",
                    "laundry_service", "technical_service"]
SMALL_PUBLIC = ["social_or_community_service", "civic_organization", "government_office",
                "public_facility", "public_safety_service", "place_of_learning",
                "educational_service", "library", "outpatient_care_facility",
                "place_of_worship", "religious_organization"]
COMMERCIAL_L1 = {"shopping", "food_and_drink", "retail", "eat_and_drink"}
SIGS = ["runs", "one_block", "gateway", "endness", "reveal"]


# ----------------------------------------------------------------------------- sites
def add_positions(S):
    """Rank of every site on its street (0 = first), street size n, endness |2u - 1|."""
    S["rank"] = S.groupby("cid").cumcount().values
    S["n"] = S.cid.map(S.groupby("cid").size()).values
    S["end"] = np.abs(2 * (S["rank"].values + 0.5) / S["n"].values - 1)
    return S


def add_bands(S, po, seg_path, corner):
    """Distance of every site to the nearest junction (as s06); NaN without the raw file."""
    S["corner"] = np.nan
    if not (seg_path and os.path.exists(seg_path)):
        return S, False
    import s06_junctions as rj
    jn, _ = rj.junctions(seg_path)
    L = po.groupby("cid").street_length_m.first()
    Ls = S.cid.map(L).values
    pos = S.x.values / np.where(Ls > 0, Ls, np.nan)
    d = rj.distance_to_junction(S.street_id.values, pos, Ls, jn)
    S["corner"] = (d < corner).astype(float)
    return S, True


# ----------------------------------------------------------------------------- N2 moments
def placement_moments(pairs, rng, B=2000):
    """Mean and variance of every signature for c theme sites placed at random among n
    positions, for each (n, c) pair."""
    rows = []
    for n, c in pairs:
        r = np.sort(np.argsort(rng.random((B, n)), axis=1)[:, :c], axis=1)
        runs = 1 + (np.diff(r, axis=1) > 1).sum(axis=1)
        gate = (r[:, 0] == 0) | (r[:, -1] == n - 1)
        endn = np.abs(2 * (r + 0.5) / n - 1).mean(axis=1)
        rev = np.minimum(r[:, 1] + 1, n - r[:, c - 2]) / n
        v = {"runs": runs, "one_block": runs == 1, "gateway": gate, "endness": endn, "reveal": rev}
        row = {"n": n, "c": c}
        for k, x in v.items():
            x = x.astype(float)
            row[f"{k}_E"], row[f"{k}_V"] = x.mean(), x.var()
        row["runs_exact"] = c * (n - c + 1) / n
        row["one_block_exact"] = (n - c + 1) / comb(n, c)
        row["gateway_exact"] = 1 - (n - c) * (n - c - 1) / (n * (n - 1))
        rows.append(row)
    return pd.DataFrame(rows)


def block_null(n, lens_obs, eprefix, cprefix, rng, B=200):
    """N2b: the theme's blocks keep their lengths and are placed at random among the other
    sites (uniform over arrangements with the same block lengths). Returns the mean and
    variance of endness, gateway, reveal and corner (None without junctions)."""
    r, c = len(lens_obs), int(lens_obs.sum())
    gaps = np.sort(np.argsort(rng.random((B, n - c + 1)), axis=1)[:, :r], axis=1)
    lens = rng.permuted(np.tile(lens_obs, (B, 1)), axis=1)
    starts = gaps + np.cumsum(lens, axis=1) - lens
    ends = starts + lens                                   # exclusive
    out = {"endness": (eprefix[ends] - eprefix[starts]).sum(axis=1) / c,
           "gateway": ((starts[:, 0] == 0) | (ends[:, -1] == n)).astype(float)}
    second_left = np.where(lens[:, 0] >= 2, starts[:, 0] + 1, starts[:, min(1, r - 1)])
    second_right = np.where(lens[:, -1] >= 2, ends[:, -1] - 2, ends[:, max(r - 2, 0)] - 1)
    out["reveal"] = np.minimum(second_left + 1, n - second_right) / n
    if cprefix is not None:
        out["corner"] = (cprefix[ends] - cprefix[starts]).sum(axis=1).astype(float)
    return {k: (v.mean(), v.var()) for k, v in out.items()}


# ----------------------------------------------------------------------------- themes
def find_themes(S, generic, a):
    n = S.groupby("cid").size()
    cnt = S.groupby(["cid", "lab"]).size().rename("c").reset_index()
    cnt["n"] = cnt.cid.map(n).values
    city_share = S.lab.value_counts(normalize=True)
    cnt["share"] = cnt.c / cnt.n
    cnt["lq"] = cnt.share / cnt.lab.map(city_share).values
    ok = ((cnt.n >= a.min_n) & (cnt.c >= a.min_c) & (cnt.share >= a.min_share) &
          (cnt.lq >= a.min_lq) & ~cnt.lab.isin(generic))
    return (cnt[ok].sort_values(["cid", "lq", "c"], ascending=[True, False, False])
               .drop_duplicates("cid").reset_index(drop=True))


def theme_signatures(S, th, mom, has_corner, rng):
    """Observed signatures of each themed street and their N2 moments."""
    T = S.merge(th[["cid", "lab"]], on=["cid", "lab"]).sort_values(["cid", "rank"])
    T["new_run"] = np.r_[True, (T.cid.values[1:] != T.cid.values[:-1]) |
                         (np.diff(T["rank"].values) != 1)]
    T["at_end"] = ((T["rank"] == 0) | (T["rank"] == T.n - 1)).astype(float)
    g = T.groupby("cid", sort=True)
    out = th.set_index("cid").copy()
    out["runs"] = g.new_run.sum()
    out["one_block"] = (out.runs == 1).astype(float)
    out["gateway"] = (g.at_end.sum() > 0).astype(float)
    out["endness"] = g.end.mean()
    k_left = g["rank"].agg(lambda r: r.iloc[1]) + 1          # 2nd theme site from the start
    k_right = out.n - g["rank"].agg(lambda r: r.iloc[-2])     # 2nd theme site from the end
    out["reveal"] = np.minimum(k_left, k_right) / out.n
    # N2b moments street by street: blocks of the theme keep their lengths
    T["run_id"] = T.groupby("cid").new_run.cumsum()
    lens_by = T.groupby(["cid", "run_id"]).size()
    first = np.searchsorted(S.cid.values, out.index.values)
    nb = {k: [] for k in ("endness", "gateway", "reveal", "corner")}
    for i, (cid, n) in enumerate(zip(out.index.values, out.n.values)):
        e = S.end.values[first[i]:first[i] + n]
        cf = S.corner.values[first[i]:first[i] + n] if has_corner else None
        m = block_null(int(n), lens_by.loc[cid].values, np.r_[0.0, np.cumsum(e)],
                       None if cf is None else np.r_[0.0, np.cumsum(cf)], rng)
        for k in nb:
            nb[k].append(m.get(k, (np.nan, np.nan)))
    for k, v in nb.items():
        if k == "corner" and not has_corner:
            continue
        v = np.array(v)
        out[f"{k}_Eb"], out[f"{k}_Vb"] = v[:, 0], v[:, 1]
    out = out.reset_index().merge(mom, on=["n", "c"], how="left")
    if has_corner:
        m = S.groupby("cid").corner.sum()
        out["corner"] = g.corner.sum().reindex(out.cid).values
        p = out.cid.map(m).values / out.n.values
        out["corner_E"] = out.c * p
        out["corner_V"] = out.c * p * (1 - p) * (out.n - out.c) / np.maximum(out.n - 1, 1)
    return out


def summarise_themes(sig, by, has_corner):
    keys = SIGS + (["corner"] if has_corner else [])
    agg = {"streets": ("cid", "size"), "sites": ("c", "sum")}
    for k in keys:
        agg[k] = (k, "sum")
        for x in ("_E", "_V", "_Eb", "_Vb"):
            if f"{k}{x}" in sig.columns:
                agg[f"{k}{x}"] = (f"{k}{x}", "sum")
    t = sig.groupby(by).agg(**agg) if by else sig.assign(_all="all").groupby("_all").agg(**agg)
    return t.reset_index()


# ----------------------------------------------------------------------------- broad types
def broad_types(S, a):
    n = S.groupby("cid").size()
    sh = pd.crosstab(S.cid, S.l1, normalize="index")
    com = sh[[c for c in sh.columns if c in COMMERCIAL_L1]].sum(axis=1)
    top, top_share = sh.idxmax(axis=1), sh.max(axis=1)
    t = np.where(com >= 0.6, "commercial", np.where(top_share >= 0.4, top, "mixed"))
    t = pd.Series(t, index=sh.index)
    t[n.reindex(t.index) < a.min_n] = "short"
    return t


def type_positions(S, has_corner):
    """Small facilities: observed vs exact N2 counts at corners, at the street ends
    (gateway) and endness, by broad street type."""
    small = S[S.lab.isin(SMALL_COMMERCIAL + SMALL_PUBLIC) & (S.stype != "short")].copy()
    small["gflag"] = ((small["rank"] == 0) | (small["rank"] == small.n - 1)).astype(float)
    grp = small.groupby(["cid", "lab"])
    d = grp.agg(c=("rank", "size"), gate=("gflag", "sum"), end=("end", "sum")).reset_index()
    d["n"] = d.cid.map(S.groupby("cid").size()).values
    d["stype"] = d.cid.map(S.groupby("cid").stype.first()).values
    n, c = d.n.values.astype(float), d.c.values.astype(float)
    fpc = (n - c) / np.maximum(n - 1, 1)
    pg = np.minimum(2 / n, 1)
    d["gate_E"], d["gate_V"] = c * pg, c * pg * (1 - pg) * fpc
    # endness of a random position: mean and variance over the n positions
    ends_by_n = {k: np.abs(2 * (np.arange(k) + 0.5) / k - 1) for k in np.unique(d.n)}
    mu = np.array([ends_by_n[k].mean() for k in d.n])
    var = np.array([ends_by_n[k].var() for k in d.n])
    d["end_E"], d["end_V"] = c * mu, c * var * fpc
    if has_corner:
        m = S.groupby("cid").corner.sum()
        d["corner"] = grp.corner.sum().values
        p = d.cid.map(m).values / n
        d["corner_E"], d["corner_V"] = c * p, c * p * (1 - p) * fpc
    keys = ["gate", "end"] + (["corner"] if has_corner else [])
    agg = {"streets": ("cid", "nunique"), "sites": ("c", "sum")}
    for k in keys:
        agg[k], agg[f"{k}_E"], agg[f"{k}_V"] = (k, "sum"), (f"{k}_E", "sum"), (f"{k}_V", "sum")
    return d.groupby(["stype", "lab"]).agg(**agg).reset_index()


def type_adjacency(S):
    """Same-label neighbours by broad street type, observed vs exact N2 expectation."""
    T = S[S.stype != "short"]
    same = (T.cid.values[1:] == T.cid.values[:-1]) & (T.lab.values[1:] == T.lab.values[:-1])
    obs = pd.Series(same.astype(float), index=T.cid.values[1:]).groupby(level=0).sum()
    cc = T.groupby(["cid", "lab"]).size()
    e = (cc * (cc - 1)).groupby(level=0).sum() / T.groupby("cid").size()
    st = T.groupby("cid").stype.first()
    pairs = T.groupby("cid").size() - 1
    df = pd.DataFrame({"stype": st, "obs": obs.reindex(st.index).fillna(0), "E": e, "pairs": pairs})
    return df.groupby("stype").agg(streets=("obs", "size"), pairs=("pairs", "sum"),
                                   same_obs=("obs", "sum"), same_E=("E", "sum")).reset_index()


# ----------------------------------------------------------------------------- city
def analyse_city(city, a):
    out_dir = os.path.join(a.out, f"R{a.R:g}", city)
    if os.path.exists(os.path.join(out_dir, "summary.json")) and not a.overwrite:
        return
    t0 = time.time()
    rng = np.random.default_rng([a.seed, zlib.crc32(city.encode())])
    po = sq.load_pois(os.path.join(a.chains, a.config), city)
    seg_path = os.path.join(a.input, city, f"{city}_segment.geoparquet")
    summ = {"city": city, "R": a.R, "pois": len(po)}
    os.makedirs(out_dir, exist_ok=True)
    leaf_l2 = po.groupby("category").l2.agg(lambda v: v.value_counts().index[0])
    for level in ("l2", "leaf"):
        q = po if level == "l2" else po.assign(l2=po.category.values)
        _, S = sq.make_sites(q, a.R)
        S["lab"] = S.l2.values
        if level == "leaf":
            S["l2_of"] = S.lab.map(leaf_l2).values
            generic = set(S.lab[(S.lab == S.l2_of) | (S.lab == S.l1)])
        else:
            generic = set(S.lab[S.lab == S.l1])
        S = add_positions(S)
        S, has_corner = add_bands(S, po, seg_path, a.corner)
        th = find_themes(S, generic, a)
        if len(th):
            mom = placement_moments(sorted(set(zip(th.n, th.c))), rng)
            sig = theme_signatures(S, th, mom, has_corner, rng)
            by_label = summarise_themes(sig, ["lab"], has_corner)
        else:
            sig, by_label = th, pd.DataFrame(columns=["lab", "streets"])
        by_label.insert(0, "city", city)
        if level == "leaf":
            by_label["l2"] = by_label.lab.map(leaf_l2).values
        by_label.to_csv(os.path.join(out_dir, f"themes_{level}.csv"), index=False)
        allt = summarise_themes(sig, None, has_corner).iloc[0].to_dict() if len(sig) else {}
        streets5 = int((S.groupby("cid").size() >= a.min_n).sum())
        summ[level] = {"sites": len(S), "streets_ge5": streets5, "themed_streets": len(th),
                       "themed_share": len(th) / max(streets5, 1),
                       "exact_check_runs": float((sig.runs_E - sig.runs_exact).abs().max())
                       if len(th) else None,
                       **{k: float(v) for k, v in allt.items() if k != "_all"}}
        if level == "l2":
            S["stype"] = S.cid.map(broad_types(S, a)).fillna("short").values
            tp = type_positions(S, has_corner)
            tp.insert(0, "city", city)
            tp.to_csv(os.path.join(out_dir, "types.csv"), index=False)
            ta = type_adjacency(S)
            ta.insert(0, "city", city)
            ta.to_csv(os.path.join(out_dir, "type_adjacency.csv"), index=False)
            summ["has_corner"] = has_corner
    summ["seconds"] = round(time.time() - t0, 1)
    json.dump(summ, open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8"), indent=1)
    s2 = summ["l2"]
    runs = f"{s2['runs'] / s2['runs_E']:.2f}" if s2.get("runs_E") else "-"
    print(f"{city}: {s2['themed_streets']:,} themed streets ({s2['themed_share']:.1%} of streets with"
          f" >= {a.min_n} sites); runs obs/E {runs} | {summ['seconds']} s", flush=True)


# ----------------------------------------------------------------------------- aggregate
def ratio_table(df, keys, by, min_streets, null="N2"):
    """Per city and group: obs/E and z; across cities: pooled ratio, median city ratio,
    cities below / above 1 with |z| > 2. null N2 uses the columns <k>_E, <k>_V, null N2b
    the columns <k>_Eb, <k>_Vb."""
    se, sv = ("_E", "_V") if null == "N2" else ("_Eb", "_Vb")
    rows = []
    for k in keys:
        if f"{k}{se}" not in df.columns:
            continue
        d = df[df.streets.astype(float) >= min_streets].copy()
        for x in (k, f"{k}{se}", f"{k}{sv}"):
            d[x] = pd.to_numeric(d[x], errors="coerce").astype(float)
        d["ratio"] = d[k] / d[f"{k}{se}"].replace(0, np.nan)
        d["z"] = (d[k] - d[f"{k}{se}"]) / np.sqrt(d[f"{k}{sv}"].replace(0, np.nan))
        g = d.groupby(by)
        t = g.agg(cities=("city", "nunique"), streets=("streets", "sum"), obs=(k, "sum"),
                  E=(f"{k}{se}", "sum"), V=(f"{k}{sv}", "sum"), median_ratio=("ratio", "median"),
                  below=("ratio", lambda r: float((r < 1).mean())),
                  z_lt2=("z", lambda z: int((z < -2).sum())), z_gt2=("z", lambda z: int((z > 2).sum())))
        t["pooled_ratio"] = t.obs / t.E
        t["pooled_z"] = (t.obs - t.E) / np.sqrt(t.V)
        t.insert(0, "signature", k)
        t.insert(1, "null", null)
        rows.append(t.reset_index())
    return pd.concat(rows, ignore_index=True)


def aggregate(a):
    root = os.path.join(a.out, f"R{a.R:g}")
    cities = sorted(c for c in os.listdir(root) if os.path.exists(os.path.join(root, c, "summary.json")))
    lines = [f"{len(cities)} cities, sites R = {a.R:g} m"]

    def load(name):
        fs = [os.path.join(root, c, name) for c in cities if os.path.exists(os.path.join(root, c, name))]
        dfs = [d for d in (pd.read_csv(f) for f in fs) if len(d)]
        return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

    summ = [json.load(open(os.path.join(root, c, "summary.json"), encoding="utf-8")) for c in cities]
    corner = all(s.get("has_corner") for s in summ)
    keys = SIGS + (["corner"] if corner else [])
    pos_keys = ["endness", "gateway", "reveal"] + (["corner"] if corner else [])
    for level in ("l2", "leaf"):
        D = load(f"themes_{level}.csv")
        if not len(D):
            continue
        by = ["lab", "l2"] if level == "leaf" else ["lab"]
        T = pd.concat([ratio_table(D, keys, by, a.min_streets, "N2"),
                       ratio_table(D, pos_keys, by, a.min_streets, "N2b")], ignore_index=True)
        T.to_csv(os.path.join(root, f"_themes_{level}.csv"), index=False)
        # overall per city (all themes together)
        cols = ["streets", "sites"] + [c for k in keys for c in (k, f"{k}_E", f"{k}_V", f"{k}_Eb", f"{k}_Vb")
                                       if c in D.columns]
        O = D.groupby("city")[cols].sum().reset_index().assign(all="all")
        TO = pd.concat([ratio_table(O, keys, ["all"], 1, "N2"),
                        ratio_table(O, pos_keys, ["all"], 1, "N2b")], ignore_index=True)
        TO.insert(0, "level", level)
        TO.to_csv(os.path.join(root, f"_themes_overall_{level}.csv"), index=False)
        share = np.median([s[level]["themed_share"] for s in summ])
        lines.append(f"\n[{level}] themed streets: median {share:.1%} of streets with >= {a.min_n} sites"
                     f" (pooled: {int(O.streets.sum()):,} streets)")
        for _, r in TO.iterrows():
            lines.append(f"  {r.signature:9s} vs {r.null:3s} pooled obs/E {r.pooled_ratio:.3f} (z {r.pooled_z:+.1f});"
                         f" median city {r.median_ratio:.3f}; cities z<-2 {r.z_lt2}, z>2 {r.z_gt2} of {r.cities}")
        for sig_name, null, label in (("runs", "N2", "contiguity: blocks obs/E (low = clustered)"),
                                      ("endness", "N2b", "position given blocks: endness obs/E (high = at the ends)")):
            top = T[(T.signature == sig_name) & (T.null == null) & (T.cities >= a.min_cities)]
            top = top.sort_values("pooled_ratio")
            lines.append(f"  {label}, themes in >= {a.min_cities} cities:")
            for _, r in pd.concat([top.head(10), top.tail(6)]).drop_duplicates().iterrows():
                lines.append(f"    {r.lab:40s} {r.pooled_ratio:.3f} (z {r.pooled_z:+.1f})  cities {r.cities},"
                             f" below 1 in {r.below:.0%}")
    P = load("types.csv")
    if len(P):
        pk = ["gate", "end"] + (["corner"] if corner else [])
        TP = ratio_table(P, pk, ["stype", "lab"], a.min_streets)
        TP["group"] = np.where(TP.lab.isin(SMALL_PUBLIC), "small public", "small commercial")
        TP.to_csv(os.path.join(root, "_types.csv"), index=False)
    A = load("type_adjacency.csv")
    if len(A):
        g = A.groupby("stype").agg(cities=("city", "nunique"), streets=("streets", "sum"),
                                   same_obs=("same_obs", "sum"), same_E=("same_E", "sum"))
        A["ratio"] = A.same_obs / A.same_E
        g["pooled_ratio"] = g.same_obs / g.same_E
        g["median_city"] = A[A.streets >= 20].groupby("stype").ratio.median()
        g.reset_index().to_csv(os.path.join(root, "_type_adjacency.csv"), index=False)
        lines.append("\nsame-category neighbours by broad street type (obs / N2):")
        for st, r in g.sort_values("streets", ascending=False).iterrows():
            lines.append(f"  {st:28s} streets {int(r.streets):>8,}  pooled {r.pooled_ratio:.3f}  "
                         f"median city {r.median_city:.3f}")
    rep = "\n".join(lines)
    open(os.path.join(root, "_report.txt"), "w", encoding="utf-8").write(rep)
    print(rep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cities", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--input", default="data/input/city_v2")
    ap.add_argument("--chains", default="data/output/revision/chains")
    ap.add_argument("--config", default="main")
    ap.add_argument("--out", default="data/output/revision/street_types")
    ap.add_argument("--R", type=float, default=3.0)
    ap.add_argument("--corner", type=float, default=15.0)
    ap.add_argument("--min-n", dest="min_n", type=int, default=5)
    ap.add_argument("--min-c", dest="min_c", type=int, default=3)
    ap.add_argument("--min-share", dest="min_share", type=float, default=0.2)
    ap.add_argument("--min-lq", dest="min_lq", type=float, default=3.0)
    ap.add_argument("--min-streets", dest="min_streets", type=int, default=3,
                    help="aggregate: themed streets a city needs for a label to count")
    ap.add_argument("--min-cities", dest="min_cities", type=int, default=10)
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
