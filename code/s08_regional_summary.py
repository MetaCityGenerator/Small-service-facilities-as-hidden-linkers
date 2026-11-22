"""
Step s08 - regional comparison of the sequence metrics (s04, s06).

Outcomes (one value per city, main spec, sites at R = 3 m):
  order_l2 / order_l1   share of neighbour information that lies in the order
  cross_l2              share of the order information that is cross-label arrangement
  same_l2               same-label neighbours, observed / N2
  mixed_l1              same-domain neighbours inside mixed streets, observed / N2
  pos_order             positional information (corner / near / mid-block) above N2, bits
Regions: North America, Europe (reference), East Asia, South & South-East Asia, Latin
America, Africa. Controls: log number of sites, log sites per street, share of POIs in
multi-POI sites. OLS with HC1 standard errors; cities with fewer than 2000 neighbouring
site pairs are left out.

Usage  python code/s08_regional_summary.py
Writes data/output/revision/sequence/main/R3/_regional.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seqlib as sq  # noqa: E402
from regions import REGION  # noqa: E402

GROUPS = ["North America", "Europe", "East Asia", "South & SE Asia", "Latin America", "Africa"]


def group_of(city):
    cont, sub = REGION[city]
    if cont == "Asia":
        return "East Asia" if sub == "East Asia" else "South & SE Asia"
    return cont


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="data/output/revision/sequence/main/R3/_summary_all.csv")
    ap.add_argument("--junctions", default="data/output/revision/junctions/main/R3/_summary_all.csv")
    a = ap.parse_args()
    S = pd.read_csv(a.seq)
    S = S[S.l2_pairs > 2000].copy()
    S["group"] = S.city.map(group_of)
    S["order_l2"] = S.l2_info_order_share
    S["order_l1"] = S.l1_info_order_share
    S["cross_l2"] = S.l2_info_cross_share_of_order
    S["same_l2"] = S.l2_same_ratio_N2
    S["mixed_l1"] = S.mixed_l1_ratio
    if os.path.exists(a.junctions):
        J = pd.read_csv(a.junctions).set_index("city")
        S["pos_order"] = S.city.map(J.I_pos - J.I_pos_N2)
    S["log_sites"] = np.log(S.sites)
    S["log_density"] = np.log(S.sites / S.streets)
    outcomes = [c for c in ("order_l2", "order_l1", "cross_l2", "same_l2", "mixed_l1", "pos_order") if c in S]
    med = S.groupby("group")[outcomes].median().reindex(GROUPS)
    cnt = S.groupby("group").size().reindex(GROUPS)
    print(f"{len(S)} cities")
    print(pd.concat([cnt.rename("n"), med], axis=1).round(3).to_string())
    rows = []
    others = [g for g in GROUPS if g != "Europe"]
    for y in outcomes:
        d = S.dropna(subset=[y])
        X = np.column_stack([np.ones(len(d))] + [(d.group == g).astype(float) for g in others]
                            + [d.log_sites, d.log_density, d.share_pois_multi])
        beta, se = sq.ols_hc1(d[y].values, X)
        names = ["const"] + others + ["log_sites", "log_density", "share_pois_multi"]
        for n, b, s in zip(names, beta, se):
            rows.append({"outcome": y, "term": n, "coef": b, "se": s, "t": b / s if s > 0 else np.nan, "n": len(d)})
    R = pd.DataFrame(rows)
    out = os.path.join(os.path.dirname(a.seq), "_regional.csv")
    R.to_csv(out, index=False)
    show = R[R.term.isin(others)].copy()
    show["est"] = show.apply(lambda r: f"{r.coef:+.3f} ({r.t:+.1f})", axis=1)
    print("\nDifference from Europe, controlling for size, density and stacking (coef, t):")
    print(show.pivot(index="term", columns="outcome", values="est").reindex(others).to_string())
    print("saved", out)


if __name__ == "__main__":
    main()
