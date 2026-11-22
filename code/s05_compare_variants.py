"""
Robustness table for s04: key sequence metrics in every run folder
(<out>/<config>/<tag>/<city>/summary.json), as medians across cities and as the median
city-by-city ratio to the main run (main/R3) for the same cities.

Usage  python code/s05_compare_variants.py [--out data/output/revision/sequence]
Writes <out>/_robustness.csv and the per-city values to <out>/_robustness_cities.csv.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

METRICS = {
    "same_l2": "same-label neighbours obs/N2 (L2)",
    "same_l1": "same-domain neighbours obs/N2 (L1)",
    "order_l2": "order share of neighbour information (L2)",
    "order_l1": "order share of neighbour information (L1)",
    "cross_l2": "cross-label share of order information (L2)",
    "cross_l1": "cross-domain share of order information (L1)",
    "mixed_l1": "same-domain neighbours in mixed streets obs/N2",
}


def city_metrics(path):
    d = json.load(open(path, encoding="utf-8"))
    m = {"city": d["city"], "pairs": d.get("l2_pairs", 0)}
    m["same_l2"] = d["l2_same_obs"] / d["l2_same_N2"]
    m["same_l1"] = d["l1_same_obs"] / d["l1_same_N2"]
    for lev in ("l2", "l1"):
        tot = d[f"{lev}_I"] - d[f"{lev}_I_N1"]
        order = d[f"{lev}_I"] - d[f"{lev}_I_N2"]
        m[f"order_{lev}"] = order / tot if tot > 0 else np.nan
        m[f"cross_{lev}"] = (d[f"{lev}_I"] - d[f"{lev}_I_NC"]) / order if order > 0 else np.nan
    m["mixed_l1"] = d.get("mixed_l1_ratio", np.nan)
    m["z_l2"] = d.get("l2_z_N2", np.nan)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/output/revision/sequence")
    a = ap.parse_args()
    runs = {}
    for f in glob.glob(os.path.join(a.out, "*", "*", "*", "summary.json")):
        parts = f.replace("\\", "/").split("/")
        runs.setdefault((parts[-4], parts[-3]), []).append(city_metrics(f))
    long = pd.DataFrame([{"config": cfg, "run": tag, **m} for (cfg, tag), lst in sorted(runs.items()) for m in lst])
    long.to_csv(os.path.join(a.out, "_robustness_cities.csv"), index=False)
    base = pd.DataFrame(runs[("main", "R3")]).set_index("city")
    rows = []
    for (cfg, tag), lst in sorted(runs.items()):
        D = pd.DataFrame(lst).set_index("city")
        ok = (D.pairs > 2000) & D.index.isin(base.index[base.pairs > 2000])
        r = {"config": cfg, "run": tag, "cities": len(D), "z_gt2": int((D.z_l2 > 2).sum())}
        for k in METRICS:
            r[k] = D.loc[ok, k].median() if k.startswith(("order", "cross")) else D[k].median()
            common = D.index.intersection(base.index)
            ratio = (D.loc[common, k] / base.loc[common, k]).replace([np.inf, -np.inf], np.nan)
            r[f"{k}_vs_main"] = ratio[ok.reindex(common).fillna(False).astype(bool).values].median() \
                if k.startswith(("order", "cross")) else ratio.median()
        rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(a.out, "_robustness.csv"), index=False)
    pd.set_option("display.width", 250)
    cols = ["config", "run", "cities", "z_gt2"] + list(METRICS)
    print(T[cols].round(3).to_string(index=False))
    print("\nmedian city-by-city ratio to main/R3:")
    print(T[["config", "run"] + [f"{k}_vs_main" for k in METRICS]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
