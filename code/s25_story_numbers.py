"""
Step s25 - numbers quoted in the text: who stands between functions, and what counts and centrality show.

The numbers of Results 2.2 to 2.4 and of the legends of Figs. 3 to 5 that are not in a table of the
Supplementary Information (s23) are computed here from the outputs of earlier steps, each with its source file
and its calculation: the sign test of every category across cities, the predefined groups relative to the
other categories of the same streets, joining against counts and network centrality, the flanks of commercial
runs, neighbour diversity, the rules of mixing pooled by region, equal density, reliability, alternation
against positional error, and the exact test at clear seams.
Needs only numpy and pandas.

  python code/s25_story_numbers.py                              from data/output/revision
  python code/s25_story_numbers.py --base results_51cities      from the shipped results

Reads  : linkers/R3/_linkers_labels.csv (s11), joints/_units_linkers.csv (s18),
         networks/R3/_labels.csv, networks/R3/_cities.csv (s16), sequence/main/R3/_flanks_consistency.csv (s04),
         clear_seams/_groups.csv (s26), <checks>/A_*, B1-B3, D_join_prob.csv (s21)
Writes : story_numbers.md, story_categories.csv (in --base)
"""
import argparse
import glob
import os
from math import comb

import numpy as np
import pandas as pd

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
GROUP_OF = {lab: g for g, labs in GROUPS.items() for lab in labs}
# two lists used only to summarise the ranking in words: everyday personal and social services (the personal
# and social categories of the predefined groups and the wellness, fitness and leisure services next to them)
# and the most common businesses of a street
PERSONAL_SOCIAL = ["personal_or_beauty_service", "wellness_service", "sport_or_fitness_facility",
                   "sport_or_recreation_club", "social_or_community_service", "civic_organization",
                   "religious_organization", "educational_service", "place_of_learning",
                   "laundry_service", "technical_service", "event_or_party_service"]
COMMON = ["restaurant", "casual_eatery", "alcoholic_beverage_venue", "non_alcoholic_beverage_venue",
          "convenience_store", "food_and_beverage_store", "financial_service"]

LINES = []


def h(t):
    LINES.append(f"\n## {t}\n\n| Quantity | Value | Source / calculation |\n|---|---|---|")


def put(name, value, src):
    LINES.append(f"| {name} | {value} | {src} |")


def sign_p(k, n):
    """Two-sided exact binomial (sign) test, P(X <= min(k, n-k)) * 2 under p = 1/2."""
    if n == 0:
        return np.nan
    m = min(k, n - k)
    return min(1.0, 2 * sum(comb(n, i) for i in range(m + 1)) / 2 ** n)


def rank(x):
    return pd.Series(x).rank().values


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    return float(np.corrcoef(rank(x[ok]), rank(y[ok]))[0, 1]), int(ok.sum())


def read(base, rel):
    return pd.read_csv(os.path.join(base, rel))


def categories(base):
    L = read(base, "linkers/R3/_linkers_labels.csv")
    J = L[(L.measure == "joins") & (L.null == "N2") & (L.cities >= 20)].copy()
    J["above_n"] = (J.above * J.cities).round().astype(int)
    J["p_sign"] = [sign_p(k, n) for k, n in zip(J.above_n, J.cities)]
    J["side"] = np.where(J.median_ratio > 1, "above", "below")
    h("Which categories stand between two different functions (vs N2, categories in >= 20 cities)")
    put("categories tested", len(J), "linkers/R3/_linkers_labels.csv (joins, N2, cities >= 20)")
    for a in (0.01, 0.05):
        up = J[(J.p_sign < a) & (J.side == "above")].sort_values("pooled_ratio", ascending=False)
        dn = J[(J.p_sign < a) & (J.side == "below")].sort_values("pooled_ratio")
        put(f"significant above 1 (sign test across cities, P < {a})", f"{len(up)}: " + ", ".join(
            f"{r.label} {r.pooled_ratio:.3f} ({r.above_n}/{r.cities})" for r in up.itertuples()),
            "pooled ratio (cities above / cities)")
        put(f"significant below 1 (P < {a})", f"{len(dn)}: " + ", ".join(
            f"{r.label} {r.pooled_ratio:.3f} ({r.above_n}/{r.cities})" for r in dn.itertuples()), "same")
    put("expected false positives at P < 0.01", f"{0.01 * len(J):.1f}", "number of tests x 0.01")
    for name, labs in (("everyday personal and social services", PERSONAL_SOCIAL), ("common businesses", COMMON)):
        d = J[J.label.isin(labs)]
        put(f"{name}: categories above 1 / tested", f"{int((d.median_ratio > 1).sum())}/{len(d)}; "
            f"median pooled ratio {d.pooled_ratio.median():.3f}", "same table")
    N3 = L[(L.measure == "joins") & (L.null == "N3") & (L.cities >= 20)]
    N2 = J
    put("spread of category ratios vs N3 (pair-preserving)", f"{N3.pooled_ratio.min():.3f}-{N3.pooled_ratio.max():.3f}, "
        f"s.d. {N3.pooled_ratio.std():.4f} ({len(N3)} categories)", "linkers/R3/_linkers_labels.csv (joins, N3)")
    put("spread vs N2, for comparison", f"{N2.pooled_ratio.min():.3f}-{N2.pooled_ratio.max():.3f}, "
        f"s.d. {N2.pooled_ratio.std():.4f}", "same, N2")
    J["group"] = J.label.map(GROUP_OF).fillna("other labels")
    J[["label", "group", "cities", "above_n", "median_ratio", "pooled_ratio", "p_sign"]] \
        .sort_values("pooled_ratio", ascending=False).to_csv(os.path.join(base, "story_categories.csv"), index=False)
    return J


def groups(base):
    U = read(base, "joints/_units_linkers.csv")
    U = U[U.unit == "segment"]
    h("Predefined groups relative to other categories on the same streets (segments)")
    for g, d in U.groupby("group"):
        k, n = int((d.vs_other > 1).sum()), len(d)
        put(g, f"{100 * (d.vs_other.median() - 1):+.1f}%; above other categories in {k}/{n} cities; "
            f"sign test P {sign_p(k, n):.2g}", "joints/_units_linkers.csv (unit segment), median city of vs_other")


def hidden(base, J):
    N = read(base, "networks/R3/_labels.csv")
    m = N.merge(J[["label", "pooled_ratio"]], on="label", how="inner") if J is not None else N
    L = read(base, "linkers/R3/_linkers_labels.csv")
    L = L[(L.measure == "joins") & (L.null == "N2")][["label", "pooled_ratio"]].rename(columns={"pooled_ratio": "j"})
    m = N.merge(L, on="label", how="inner")
    h("Hidden from counts and centrality")
    for col, name in (("sites_pct", "number of sites"), ("betweenness_binary_pct", "binary betweenness (raw network)"),
                      ("betweenness_pct", "weighted betweenness (raw network)")):
        r, n = spearman(m[col], m.j)
        put(f"joining vs {name}", f"Spearman {r:+.2f} ({n} categories)",
            "networks/R3/_labels.csv (within-city percentiles) x linkers pooled ratio vs N2")
    C = read(base, "networks/R3/_cities.csv")
    for col in ("rho_betweenness_binary_sites", "rho_betweenness_sites", "rho_strength_sites"):
        if col in C:
            put(f"{col} (median city)", f"{C[col].median():.2f} (10-90%: {C[col].quantile(.1):.2f}-{C[col].quantile(.9):.2f})",
                "networks/R3/_cities.csv")


def flanks(base):
    F = read(base, "sequence/main/R3/_flanks_consistency.csv")
    h("Flanks of commercial runs (non-commercial categories next to >= 3 shopping/food sites, vs elsewhere on the street)")
    for lab in ["personal_or_beauty_service", "laundry_service", "technical_service", "wellness_service",
                "social_or_community_service", "place_of_worship", "government_office"]:
        r = F[F.l2 == lab]
        if len(r):
            r = r.iloc[0]
            put(lab, f"{r.pooled_ratio:.3f} (above 1 in {r.above * 100:.0f}% of {int(r.n)} cities)",
                "sequence/main/R3/_flanks_consistency.csv")


def neighbour_diversity(checks, J):
    """Across categories: those of the ranking (linkers, >= 20 cities). Within cities: all categories with
    >= 100 interior sites, in cities with >= 10 such categories (as in Supplementary Fig. 5)."""
    D = pd.read_csv(os.path.join(checks, "D_join_prob.csv"))
    h("Neighbour diversity predicts joining (s21 D)")
    w = D.assign(o=D["mean"] * D["size"], p=D.pred * D["size"])
    P = w.groupby("c").agg(o=("o", "sum"), p=("p", "sum"), n=("size", "sum"))
    P = P[P.index.isin(J.label)]
    r, n = spearman(P.p / P.n, P.o / P.n)
    put("Spearman across categories (pooled over cities)", f"{r:.2f} ({n} categories, those of the ranking)",
        "D_join_prob.csv: size-weighted mean of observed share and of J_c per category")
    within = [np.corrcoef(d.pred, d["mean"])[0, 1]
              for c, d in D[D["size"] >= 100].groupby("city") if len(d) >= 10]      # as in Supplementary Fig. 5
    put("Pearson within cities (categories with >= 100 interior sites; cities with >= 10)",
        f"median {np.median(within):.2f} ({len(within)} cities)", "D_join_prob.csv")
    gw = D.assign(g=D.pred - D["mean"]).groupby("city").apply(lambda d: np.average(d.g, weights=d["size"]))
    put("prediction minus observation", f"median city {gw.median():+.3f}", "size-weighted within city")


def regions(checks):
    B3 = pd.read_csv(os.path.join(checks, "B3_region_pooled.csv"))
    h("Rules of mixing pooled by region (s21 B3)")
    for f in ["link_personal", "link_public", "link_commerce", "interleave_log2", "inserts", "long_blocks"]:
        d = B3[B3.feature == f]
        parts = [f"{r.region} {r.pooled:.4f} ({r.lo:.4f}-{r.hi:.4f})" for r in d.itertuples()]
        base_one = 0.0 if f == "interleave_log2" else 1.0
        above = [r.region for r in d.itertuples() if r.lo > base_one]
        below = [r.region for r in d.itertuples() if r.hi < base_one]
        put(f, "; ".join(parts) + f". Interval above {base_one:g}: {', '.join(above) or 'none'}; "
            f"below: {', '.join(below) or 'none'}", "B3_region_pooled.csv")
    B2 = pd.read_csv(os.path.join(checks, "B2_thinned.csv"))
    h("Equal density (s21 B2) and reliability (s21 B1)")
    for f in ["like_order", "like_order_share", "info_order"]:
        d = B2[B2.feature == f].set_index("version")
        if len(d):
            put(f"{f}: share between regions full -> thinned", f"{d.loc['full', 'share']:.2f} (P {d.loc['full', 'p']:.3g}) -> "
                f"{d.loc['thinned', 'share']:.2f} (P {d.loc['thinned', 'p']:.3g})", "B2_thinned.csv")
    B1 = pd.read_csv(os.path.join(checks, "B1_reliability.csv"))
    for fam, d in B1.groupby("family"):
        # the table holds two decimals, so a median of two values can end in 5: round half up, as the figure does
        put(f"split-half reliability, features of {fam}", f"median {d.reliability_full.median() + 1e-9:.2f} ({len(d)} features)",
            "B1_reliability.csv")


def interleave(checks):
    f = glob.glob(os.path.join(checks, "A_interleave_noise*.csv"))
    if not f:
        return
    A = pd.read_csv(f[0])
    h("Alternation and positional error (s21 A)")
    for g in (0.0, 5.0, 10.0):
        o = A[(A.world == "observed") & (A.min_gap == g)]
        o = o[o.n_alt >= 30] if "n_alt" in o else o     # as in the figure and SI: at least 30 observed alternations
        put(f"IX observed, gaps >= {g:g} m", f"median {o.IX.median():.3f}; above 1 in {int((o.IX > 1).sum())}/{len(o)} cities",
            os.path.basename(f[0]))
        for sd in (5.0, 10.0):
            nz = A[(A.world != "observed") & (A.min_gap == g) & (A.noise_sd == sd)]
            if len(nz):
                put(f"IX noise world sd {sd:g} m, gaps >= {g:g} m", f"median {nz.IX.median():.3f}", os.path.basename(f[0]))


def clear_seams(base):
    p = os.path.join(base, "clear_seams/_groups.csv")
    if not os.path.exists(p):
        return
    T = pd.read_csv(p)
    h("Exact test at clear seams (s26: one site between runs of >= k sites of two other letters)")
    t1 = T[T.test == "T1_wedge"] if "test" in T else T
    for k in (1, 2):
        for g, d in t1[t1.k == k].groupby("group"):
            dd = d[d.E >= 5]
            kk = int((dd.O / dd.E > 1).sum())
            put(f"k={k}, {g}", f"pooled {d.O.sum() / d.E.sum():.3f}; above 1 in {kk}/{len(dd)} cities (E >= 5); "
                f"sign test P {sign_p(kk, len(dd)):.2g}", "clear_seams/_groups.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/output/revision")
    ap.add_argument("--checks", default=None, help="default: <base>/checks")
    a = ap.parse_args()
    checks = a.checks or os.path.join(a.base, "checks")
    LINES.append("# Numbers quoted in the text\n\nGenerated by s25_story_numbers.py from the outputs of earlier steps. "
                 f"Checks read from `{checks}`.")
    J = categories(a.base)
    groups(a.base)
    hidden(a.base, J)
    flanks(a.base)
    if os.path.exists(os.path.join(checks, "D_join_prob.csv")):
        neighbour_diversity(checks, J)
        regions(checks)
        interleave(checks)
    clear_seams(a.base)
    out = os.path.join(a.base, "story_numbers.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(LINES) + "\n")
    print("\n".join(LINES))


if __name__ == "__main__":
    main()
