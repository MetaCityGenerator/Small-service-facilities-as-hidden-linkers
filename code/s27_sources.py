"""Sources of the Overture places in each study area (Supplementary Section S1.3, Supplementary Table 3).

Each Overture place lists the datasets it was assembled from; the first listed dataset is counted as its
source. For every city in data/input/city_v2/ the script counts the places in the study area by source and
writes

    <out>/_sources.csv                    city, dataset, places, share
    <base>/si_tables/S1_3_sources.md      Supplementary Table 3 (shares by city; all cities pooled)

Usage  python code/s27_sources.py                      every city with a place file
       python code/s27_sources.py --base results_51cities --from-csv
                                                      rebuild the table from <base>/sources/_sources.csv
Needs pandas and pyarrow.
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from regions import REGION  # noqa: E402

MAIN = ["meta", "Foursquare", "Microsoft", "BrightQuery", "AllThePlaces"]
LABEL = {"meta": "Meta"}
ORDER = ["North America", "Europe", "East Asia", "South & South-East Asia", "Latin America", "Africa"]


def count_sources(input_dir, out):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    rows = []
    for c in sorted(x for x in os.listdir(input_dir) if x in REGION):
        p = os.path.join(input_dir, c, f"{c}_place.geoparquet")
        if not os.path.exists(p):
            continue
        t = pq.read_table(p, columns=["sources"])
        first = pc.list_element(t.column("sources").combine_chunks(), 0)
        ds = pd.Series(pc.struct_field(first, "dataset").to_numpy(zero_copy_only=False)).fillna("unknown")
        vc = ds.value_counts()
        for k, v in vc.items():
            rows.append(dict(city=c, dataset=k, places=int(v), share=v / len(ds)))
        print(c, ", ".join(f"{k} {v / len(ds):.2f}" for k, v in vc.items()), flush=True)
    os.makedirs(out, exist_ok=True)
    Q = pd.DataFrame(rows)
    Q.to_csv(os.path.join(out, "_sources.csv"), index=False)
    return Q


def table(Q, base):
    T = pd.read_csv(os.path.join(base, "cities_table1.csv"))
    T["_o"] = T.region.map(ORDER.index)
    T = T.sort_values(["_o", "name"])
    P = Q.pivot_table(index="city", columns="dataset", values="places", aggfunc="sum", fill_value=0)
    cols = [c for c in MAIN if c in P.columns]
    head = ["City"] + [LABEL.get(c, c) for c in cols] + ["Other"]
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for r in T.itertuples():
        if r.city not in P.index:
            continue
        s = P.loc[r.city] / P.loc[r.city].sum()
        name = {"Bengaluru": "Bangalore"}.get(r.name, r.name) + ("*" if bool(r.excl) else "")
        lines.append("| " + " | ".join([name] + [f"{s[c]:.2f}" for c in cols] + [f"{max(1 - s[cols].sum(), 0):.2f}"]) + " |")
    tot = P.loc[[c for c in T.city if c in P.index]].sum()
    tot = tot / tot.sum()
    lines.append("| " + " | ".join(["**All cities**"] + [f"**{tot[c]:.2f}**" for c in cols]
                                   + [f"**{max(1 - tot[cols].sum(), 0):.2f}**"]) + " |")
    os.makedirs(os.path.join(base, "si_tables"), exist_ok=True)
    with open(os.path.join(base, "si_tables", "S1_3_sources.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"all cities: " + ", ".join(f"{LABEL.get(c, c)} {tot[c]:.2f}" for c in cols))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/input/city_v2")
    ap.add_argument("--base", default="data/output/revision")
    ap.add_argument("--from-csv", dest="from_csv", action="store_true",
                    help="rebuild the table from <base>/sources/_sources.csv without reading the places")
    a = ap.parse_args()
    out = os.path.join(a.base, "sources")
    if a.from_csv:
        Q = pd.read_csv(os.path.join(out, "_sources.csv"))
    else:
        Q = count_sources(a.input, out)
    table(Q, a.base)


if __name__ == "__main__":
    main()
