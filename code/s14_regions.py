"""
Step s14 - one grammar, regional dialects?

Every rule of the street grammar (s04, s09, s10, s11, s12, s13) as one value per city,
then compared across six regions: North America, Europe (reference), East Asia, South &
South-East Asia, Latin America, Africa.

Features (sites at R = 3 m, main specification)
  aggregation    like_street     same-label neighbours, within-street shuffle / city shuffle
                                 (do like functions share streets?)                    s04
  pairs          like_order      same-label neighbours, observed / within-street shuffle s04
                 like_order_share  share of log(observed / city shuffle) that is order   s04
                 info_order      share of the information between neighbours in order    s04
                 local_div       order effect on local diversity, 5-site windows,
                                 % of the within-street shuffle                        s10
                 food_apart      food & drink next to business or civic sites, obs / N2   s13
  themes         themed_share    streets with a theme (share of streets >= 5 sites)      s09
                 theme_block     theme in one block, observed / N2                       s09
  linkers        link_public     small public services between two different functions,
                                 observed / N2 (link_personal, link_commerce likewise)   s11
  beyond pairs   j2              J2 observed / N3 - 1 (six letters)                       s12
                 interleave      log2 of A-B-A-B over A-A-B-B, both against N3            s12
                 inserts         A-x-A against N3                                         s12
                 long_blocks     runs of >= 5 sites against N3 (six letters pooled)      s12
Per feature: the share of cities on the side of the rule (above or below 1), regional
medians, a permutation test of differences between regions (Kruskal-Wallis H, 10,000
permutations of the region labels), and OLS with HC1 errors (Europe the reference;
controls: log sites, log sites per street, share of POIs in multi-POI sites, diversity of
the city's labels (expected local diversity under the city shuffle)). All features together
(standardised, cities with every feature): share of the variance between regions and its
permutation p (raw and after the controls), and the first two principal components.

Writes <out>/_features.csv, _regional_medians.csv, _regional_ols.csv, _universality.csv,
_variance_between.csv, _pca.csv, _pca_loadings.csv, _report.txt
Usage  python code/s14_regions.py
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seqlib as sq  # noqa: E402
from s08_regional_summary import GROUPS, group_of  # noqa: E402
from s11_linkers import GROUPS as LINK_GROUPS  # noqa: E402

FEATURES = [  # key, label, family, value of no rule (null)
    ("like_street", "Like with like on the same street (N2 / N1)", "aggregation", 1.0),
    ("like_order", "Like with like as neighbours (obs / N2)", "pairs", 1.0),
    ("like_order_share", "Order share of like-with-like (log)", "pairs", 0.0),
    ("info_order", "Order share of neighbour information", "pairs", 0.0),
    ("local_div", "Local diversity, order effect (% of N2)", "pairs", 0.0),
    ("food_apart", "Food next to business or civic (obs / N2)", "pairs", 1.0),
    ("themed_share", "Streets with a theme (share)", "themes", np.nan),
    ("theme_block", "Theme in one block (obs / N2)", "themes", 1.0),
    ("link_public", "Small public services as linkers (obs / N2)", "linkers", 1.0),
    ("link_personal", "Personal services as linkers (obs / N2)", "linkers", 1.0),
    ("link_commerce", "Everyday commerce as linkers (obs / N2)", "linkers", 1.0),
    ("j2", "Order beyond pairs, J2 (obs / N3 - 1)", "beyond pairs", 0.0),
    ("interleave", "Interleave rather than hand over (log2)", "beyond pairs", 0.0),
    ("inserts", "Single inserts A-x-A (obs / N3)", "beyond pairs", 1.0),
    ("long_blocks", "Runs of >= 5 sites (obs / N3)", "beyond pairs", 1.0),
]
CONTROLS = ["log_sites", "log_density", "share_pois_multi", "label_div"]


def family(w):
    s = w.split("-")
    if len(s) == 3:
        return "return" if s[0] == s[2] and s[0] != s[1] else "other3"
    a, b, c, d = s
    if a == c and b == d and a != b:
        return "alternation"
    if a == b and c == d and a != c:
        return "clean switch"
    return "other4"


def city_features(city, a):
    f = {"city": city}
    # local diversity (s10): level 2, 5-site windows, streets with >= 10 sites
    p = os.path.join(a.local, city, "local_diversity.csv")
    if os.path.exists(p):
        L = pd.read_csv(p)
        r = L[(L.level == "l2") & (L.r == 5) & (L["sample"] == "common")]
        if len(r):
            r = r.iloc[0]
            f["local_div"] = 100 * (r.D_obs - r.D_N2) / r.D_N2
            f["label_div"] = r.D_N1
    # themes (s09)
    p = os.path.join(a.themes, city, "summary.json")
    if os.path.exists(p):
        t = json.load(open(p, encoding="utf-8")).get("l2", {})
        if t.get("streets_ge5"):
            f["themed_share"] = t.get("themed_share", np.nan)
        if t.get("one_block_E"):
            f["theme_block"] = t["one_block"] / t["one_block_E"]
    # linkers (s11)
    p = os.path.join(a.linkers, city, "linkers.csv")
    if os.path.exists(p):
        K = pd.read_csv(p)
        for key, grp in (("link_public", "small public services"), ("link_personal", "personal services"),
                         ("link_commerce", "everyday commerce")):
            d = K[K.label.isin(LINK_GROUPS[grp])]
            if d.joins_N2.sum() >= 20:
                f[key] = d.joins.sum() / d.joins_N2.sum()
    # beyond pairs (s12)
    p = os.path.join(a.phrases, city, "j2.csv")
    if os.path.exists(p):
        J = pd.read_csv(p).set_index("level")
        if "letters6" in J.index:
            f["j2"] = J.loc["letters6", "J2_obs"] / J.loc["letters6", "J2_N3"] - 1
    p = os.path.join(a.phrases, city, "words.csv")
    if os.path.exists(p):
        W = pd.read_csv(p)
        W["fam"] = W.word.map(family)
        g = W.groupby("fam")[["obs", "N3"]].sum()
        if {"alternation", "clean switch"} <= set(g.index) and (g.loc[["alternation", "clean switch"], "N3"] >= 5).all():
            f["interleave"] = np.log2((g.loc["alternation", "obs"] / g.loc["alternation", "N3"]) /
                                      (g.loc["clean switch", "obs"] / g.loc["clean switch", "N3"]))
        if "return" in g.index and g.loc["return", "N3"] >= 5:
            f["inserts"] = g.loc["return", "obs"] / g.loc["return", "N3"]
    p = os.path.join(a.phrases, city, "runs.csv")
    if os.path.exists(p):
        R = pd.read_csv(p)
        d = R[R.length >= 5]
        if d.N3.sum() >= 5:
            f["long_blocks"] = d.obs.sum() / d.N3.sum()
    # food apart (s13, six letters)
    p = os.path.join(a.grammar, city, "pairs_letters6.csv")
    if os.path.exists(p):
        P = pd.read_csv(p)
        d = P[((P.a == "B") & (P.b == "F")) | ((P.a == "C") & (P.b == "F"))]
        if d.E2.sum() >= 20:
            f["food_apart"] = d.O.sum() / d.E2.sum()
    return f


def h_stat(rk, g):
    """Kruskal-Wallis H (no tie correction) from the ranks rk of the values, groups g."""
    n = len(rk)
    h = 0.0
    for k in np.unique(g):
        m = g == k
        h += m.sum() * (rk[m].mean() - (n + 1) / 2) ** 2
    return 12 / (n * (n + 1)) * h


def perm_p(stat, y, g, rng, reps):
    obs = stat(y, g)
    sims = np.array([stat(y, rng.permutation(g)) for _ in range(reps)])
    return obs, (1 + (sims >= obs - 1e-12).sum()) / (reps + 1)


def between_share(Z, g):
    """Share of the total sum of squares (standardised features) that lies between groups."""
    tot = ((Z - Z.mean(0)) ** 2).sum()
    btw = sum((g == k).sum() * ((Z[g == k].mean(0) - Z.mean(0)) ** 2).sum() for k in np.unique(g))
    return btw / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="data/output/revision/sequence/main/R3/_summary_all.csv")
    ap.add_argument("--local", default="data/output/revision/local_diversity/R3")
    ap.add_argument("--themes", default="data/output/revision/street_types/R3")
    ap.add_argument("--linkers", default="data/output/revision/linkers/R3")
    ap.add_argument("--phrases", default="data/output/revision/phrases/R3")
    ap.add_argument("--grammar", default="data/output/revision/grammar/R3")
    ap.add_argument("--out", default="data/output/revision/dialects")
    ap.add_argument("--min-pairs", dest="min_pairs", type=int, default=2000,
                    help="cities with fewer neighbouring site pairs are left out (as s08)")
    ap.add_argument("--reps", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    S = pd.read_csv(a.seq)
    S["group"] = S.city.map(group_of)
    S["like_order"] = S.l2_same_obs / S.l2_same_N2
    S["like_street"] = S.l2_same_N2 / S.l2_same_N1
    S["like_order_share"] = np.log(S.like_order) / np.log(S.l2_same_obs / S.l2_same_N1)
    S["info_order"] = S.l2_info_order_share
    S["log_sites"] = np.log(S.sites)
    S["log_density"] = np.log(S.sites / S.streets)
    F = pd.DataFrame([city_features(c, a) for c in S.city])
    D = S[["city", "group", "l2_pairs", "like_street", "like_order", "like_order_share", "info_order",
           "log_sites", "log_density", "share_pois_multi"]].merge(F, on="city", how="left")
    D["kept"] = D.l2_pairs >= a.min_pairs
    os.makedirs(a.out, exist_ok=True)
    D.to_csv(os.path.join(a.out, "_features.csv"), index=False)
    D = D[D.kept].copy()
    if len(D) < 2:
        print(f"{len(D)} cities with at least {a.min_pairs} neighbouring pairs: too few to compare regions; "
              "the city features are in _features.csv")
        return
    keys = [k for k, *_ in FEATURES]
    lines = [f"{len(D)} cities (>= {a.min_pairs} neighbouring site pairs); regions: " +
             ", ".join(f"{g} {int((D.group == g).sum())}" for g in GROUPS)]
    # universality and regional medians
    med = D.groupby("group")[keys].median().reindex(GROUPS)
    med.loc["all"] = D[keys].median()
    med.T.to_csv(os.path.join(a.out, "_regional_medians.csv"))
    rows, others, uni = [], [g for g in GROUPS if g != "Europe"], []
    lines.append("\nfeature: all-city median [cities on the rule side of the null] | regional medians "
                 + " / ".join(GROUPS) + " | regions differ (Kruskal-Wallis, permutation p)")
    for key, label, fam, null in FEATURES:
        d = D.dropna(subset=[key])
        y, g = d[key].values, d.group.values
        side = ""
        H, p = perm_p(h_stat, pd.Series(y).rank().values, g, rng, a.reps)
        if np.isfinite(null):
            hi, lo = int((y > null).sum()), int((y < null).sum())
            side = f"[{max(hi, lo)}/{len(y)} {'above' if hi >= lo else 'below'}]"
            uni.append({"feature": key, "label": label, "family": fam, "null": null, "cities": len(y),
                        "above": hi, "below": lo, "direction": "above" if hi >= lo else "below",
                        "median": float(np.median(y)), "kw_H": H, "kw_p": p})
        else:
            uni.append({"feature": key, "label": label, "family": fam, "null": null, "cities": len(y),
                        "median": float(np.median(y)), "kw_H": H, "kw_p": p})
        regs = " / ".join(f"{med.loc[gr, key]:.3f}" for gr in GROUPS)
        lines.append(f"  {key} ({fam}): {np.median(y):.3f} {side} | {regs} | H {H:.1f}, p {p:.3f}")
        X = np.column_stack([np.ones(len(d))] + [(d.group == gr).astype(float) for gr in others]
                            + [d[c].fillna(d[c].median()) for c in CONTROLS])
        beta, se = sq.ols_hc1(y, X)
        for n_, b, s in zip(["const"] + others + CONTROLS, beta, se):
            rows.append({"feature": key, "label": label, "family": fam, "term": n_, "coef": b, "se": s,
                         "t": b / s if s > 0 else np.nan, "n": len(d), "kw_H": H, "kw_p": p})
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(a.out, "_regional_ols.csv"), index=False)
    pd.DataFrame(uni).to_csv(os.path.join(a.out, "_universality.csv"), index=False)
    show = R[R.term.isin(others)].copy()
    show["est"] = show.apply(lambda r: f"{r.coef:+.3f}{'*' if abs(r.t) >= 1.96 else ' '}", axis=1)
    lines.append("\ndifference from Europe with controls (OLS, HC1; * |t| >= 1.96):")
    lines += ["  " + s for s in show.pivot(index="feature", columns="term", values="est")
              .reindex(index=keys, columns=others).to_string().split("\n")]
    # all features together
    M = D.dropna(subset=keys)
    Z = ((M[keys] - M[keys].mean()) / M[keys].std()).values
    g = M.group.values
    share, p = perm_p(between_share, Z, g, rng, a.reps)
    Xc = np.column_stack([np.ones(len(M))] + [M[c].values for c in CONTROLS])
    Zr = Z - Xc @ np.linalg.lstsq(Xc, Z, rcond=None)[0]
    share_r, p_r = perm_p(between_share, Zr / Zr.std(0), g, rng, a.reps)
    chance = (len(GROUPS) - 1) / max(len(M) - 1, 1)
    lines.append(f"\nall {len(keys)} features, {len(M)} cities with every feature: share of variance between regions"
                 f" {share:.2f} (permutation p {p:.4f}); after the controls {share_r:.2f} (p {p_r:.4f});"
                 f" expected by chance about {chance:.2f}")
    vb = [{"set": "all features", "features": len(keys), "cities": len(M), "between": share, "p": p,
           "between_controls": share_r, "p_controls": p_r, "chance": chance}]
    Zrs = Zr / Zr.std(0)
    for fam in dict.fromkeys(f for _, _, f, _ in FEATURES):
        ks = [k for k, _, f, _ in FEATURES if f == fam]
        idx = [keys.index(k) for k in ks]
        s1, p1 = perm_p(between_share, Z[:, idx], g, rng, a.reps)
        s2, p2 = perm_p(between_share, Zrs[:, idx], g, rng, a.reps)
        lines.append(f"  {fam} ({len(ks)}): between regions {s1:.2f} (p {p1:.4f}); after the controls {s2:.2f}"
                     f" (p {p2:.4f})")
        vb.append({"set": fam, "features": len(ks), "cities": len(M), "between": s1, "p": p1,
                   "between_controls": s2, "p_controls": p2, "chance": chance})
    pd.DataFrame(vb).to_csv(os.path.join(a.out, "_variance_between.csv"), index=False)
    U, sv, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    pcs = U[:, :2] * sv[:2]
    expl = sv ** 2 / (sv ** 2).sum()
    pc = pd.DataFrame({"city": M.city.values, "group": g, "PC1": pcs[:, 0], "PC2": pcs[:, 1]})
    pc.to_csv(os.path.join(a.out, "_pca.csv"), index=False)
    load = pd.DataFrame(Vt[:2].T, index=keys, columns=["PC1", "PC2"])
    load.to_csv(os.path.join(a.out, "_pca_loadings.csv"))
    lines.append(f"  principal components: PC1 {expl[0]:.0%}, PC2 {expl[1]:.0%} of the variance; loadings:")
    lines += ["    " + s for s in load.round(2).to_string().split("\n")]
    lines.append("  regional means of PC1, PC2: " + "; ".join(
        f"{gr} {pc[pc.group == gr].PC1.mean():+.2f}, {pc[pc.group == gr].PC2.mean():+.2f}" for gr in GROUPS))
    rep = "\n".join(lines)
    open(os.path.join(a.out, "_report.txt"), "w", encoding="utf-8").write(rep)
    print(rep)


if __name__ == "__main__":
    main()
