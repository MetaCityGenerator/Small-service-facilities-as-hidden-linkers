"""
Step s06 - corners and mid-block: where along the street do functions sit?

Junctions come from the Overture connectors of every road segment (raw file
data/input/city_v2/<city>/<city>_segment.geoparquet). A connector is a junction when at
least three road arms meet there (a connector inside a segment counts two arms), using
drivable and pedestrian street classes only (motorway ... living_street, pedestrian).
For every site (POIs within R m merged, as in s04) we take the distance along its segment
to the nearest junction and sort it into bands: corner (< 15 m), near (15-30 m) and
mid-block (>= 30 m).

Null model N2 keeps the positions of the sites on every street and permutes the labels
within the street, so the expectation for label c in band b is sum over streets of
n_c * k_b / n (exact; hypergeometric variance for the z-score).

Per city (<out>/<config>/R<R>/<city>/):
  bands.csv     observed and expected sites per level-2 label and band, z-scores
  summary.json  share of segment ends that are junctions; share of sites per band;
                positional information I(label; band) observed, under N2 and under N1
Aggregate: _bands_consistency.csv (pooled corner and mid-block ratios across cities)
and _report.txt.

Usage
  python code/s06_junctions.py --all
  python code/s06_junctions.py --aggregate
"""
import argparse
import json
import os
import sys
import time
import zlib

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seqlib as sq  # noqa: E402
from regions import REGION  # noqa: E402

STREET_CLASSES = ["motorway", "trunk", "primary", "secondary", "tertiary", "unclassified",
                  "residential", "living_street", "pedestrian"]
BANDS = ["corner", "near", "mid"]


def junctions(seg_path):
    """Junction positions (normalised 0-1 along the segment) for every segment id."""
    t = pq.read_table(seg_path, columns=["id", "class", "connectors"])
    t = t.filter(pc.is_in(t["class"], value_set=pa.array(STREET_CLASSES)))
    lst = t.column("connectors").combine_chunks()
    parent = pc.list_parent_indices(lst).to_numpy()
    flat = lst.flatten()
    ids = t.column("id").to_numpy(zero_copy_only=False)
    cn = pd.DataFrame({"seg": ids[parent],
                       "conn": flat.field("connector_id").to_numpy(zero_copy_only=False),
                       "at": flat.field("at").to_numpy(zero_copy_only=False)})
    interior = (cn["at"] > 1e-6) & (cn["at"] < 1 - 1e-6)
    cn["arms"] = np.where(interior, 2, 1)
    deg = cn.groupby("conn").arms.sum()
    cn["junction"] = cn.conn.map(deg).values >= 3
    ends = cn[~interior]
    info = {"share_segment_ends_junction": float(ends.junction.mean()),
            "share_junctions_interior": float(interior[cn.junction].mean())}
    return cn[cn.junction][["seg", "at"]], info


def distance_to_junction(street_id, pos, length, jn):
    """Distance (m) along the segment from each point to the nearest junction."""
    df = pd.DataFrame({"seg": street_id, "pos": pos, "L": length})
    df["i"] = np.arange(len(df))
    m = df.merge(jn, on="seg", how="inner")
    m["d"] = (m.pos - m["at"]).abs() * m.L
    d = m.groupby("i").d.min()
    out = np.full(len(df), np.inf)
    out[d.index.values] = d.values
    return out


def band_of(d, corner, near):
    return np.where(d < corner, 0, np.where(d < near, 1, 2))


def label_band_mi(lab, band, K):
    C = np.bincount(lab * 3 + band, minlength=K * 3).reshape(K, 3).astype(float)
    P = C / C.sum()
    pl, pb = P.sum(1), P.sum(0)
    nz = P > 0
    return float((P[nz] * np.log2(P[nz] / np.outer(pl, pb)[nz])).sum())


def analyse_city(city, a):
    out_dir = os.path.join(a.out, a.config, f"R{a.R:g}", city)
    if os.path.exists(os.path.join(out_dir, "summary.json")) and not a.overwrite:
        return
    t0 = time.time()
    seg_path = os.path.join(a.input, city, f"{city}_segment.geoparquet")
    if not os.path.exists(seg_path):
        print(f"{city}: no raw segment file, skipped", flush=True)
        return
    jn, info = junctions(seg_path)
    po = sq.load_pois(os.path.join(a.chains, a.config), city)
    site, S = sq.make_sites(po, a.R)
    L = po.groupby("cid").street_length_m.first()
    S["L"] = S.cid.map(L).values
    S["pos"] = S.x / S.L.replace(0, np.nan)
    S["d"] = distance_to_junction(S.street_id.values, S.pos.values, S.L.values, jn)
    S["band"] = band_of(S.d.values, a.corner, a.near)
    # streets with >= 3 sites and more than one band present carry the positional signal
    n_s = S.groupby("cid").size()
    nb = S.groupby("cid").band.nunique()
    keep = S.cid.map((n_s >= 3) & (nb >= 2)).values
    T = S[keep].reset_index(drop=True)
    lab, cats = sq.codes(T.l2.values)
    K = len(cats)
    cid = pd.factorize(T.cid)[0]
    band = T.band.values
    # exact N2 expectation per label and band
    cnt = pd.DataFrame({"s": cid, "c": lab, "b": band})
    n_sc = cnt.groupby(["s", "c"]).size().rename("na").reset_index()
    k_sb = cnt.groupby(["s", "b"]).size().unstack(fill_value=0).reindex(columns=[0, 1, 2], fill_value=0)
    n_str = cnt.groupby("s").size()
    rows = []
    for b, bname in enumerate(BANDS):
        kb = n_sc.s.map(k_sb[b]).values
        n = n_sc.s.map(n_str).values
        p = n_sc.na.values / n
        e = n_sc.na.values * kb / n
        v = kb * p * (1 - p) * (n - kb) / np.maximum(n - 1, 1)
        o = cnt[cnt.b == b].groupby("c").size().reindex(range(K), fill_value=0).values
        E = np.bincount(n_sc.c.values, weights=e, minlength=K)
        V = np.bincount(n_sc.c.values, weights=v, minlength=K)
        rows.append(pd.DataFrame({"l2": cats, "band": bname, "O": o, "E": E, "V": V}))
    res = pd.concat(rows)
    res["ratio"] = res.O / res.E.replace(0, np.nan)
    res["z"] = (res.O - res.E) / np.sqrt(res.V.replace(0, np.nan))
    os.makedirs(out_dir, exist_ok=True)
    res.to_csv(os.path.join(out_dir, "bands.csv"), index=False)
    rng = np.random.default_rng([a.seed, zlib.crc32(city.encode())])
    I = label_band_mi(lab, band, K)
    I2 = np.mean([label_band_mi(lab[np.lexsort((rng.random(len(lab)), cid))], band, K) for _ in range(a.reps)])
    I1 = np.mean([label_band_mi(rng.permutation(lab), band, K) for _ in range(a.reps)])
    summ = dict(city=city, config=a.config, R=a.R, corner_m=a.corner, near_m=a.near, sites=len(S),
                sites_used=len(T), **info,
                **{f"share_sites_{bn}": float((S.band == b).mean()) for b, bn in enumerate(BANDS)},
                I_pos=I, I_pos_N2=float(I2), I_pos_N1=float(I1), seconds=round(time.time() - t0, 1))
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f)
    print(f"{city}: ends at junctions {info['share_segment_ends_junction']:.2f}, sites at corners "
          f"{summ['share_sites_corner']:.2f}, positional information obs {I:.4f} / N2 {I2:.4f} bits"
          f" | {summ['seconds']} s", flush=True)


def aggregate(a):
    rd = os.path.join(a.out, a.config, f"R{a.R:g}")
    cities = sorted(c for c in os.listdir(rd) if os.path.exists(os.path.join(rd, c, "summary.json")))
    S = pd.DataFrame([json.load(open(os.path.join(rd, c, "summary.json"), encoding="utf-8")) for c in cities])
    S["continent"] = S.city.map(lambda c: REGION.get(c, ("?", "?"))[0])
    S["pos_order_info"] = S.I_pos - S.I_pos_N2
    seq = os.path.join(a.seq_out, a.config, f"R{a.R:g}", "_summary_all.csv")
    if os.path.exists(seq):
        Q = pd.read_csv(seq).set_index("city")
        S["adj_order_info"] = S.city.map(Q.l2_I - Q.l2_I_N2)
        S["pos_vs_adj"] = S.pos_order_info / S.adj_order_info
    S.to_csv(os.path.join(rd, "_summary_all.csv"), index=False)
    B = pd.concat([pd.read_csv(os.path.join(rd, c, "bands.csv")).assign(city=c) for c in cities])
    B = B[B.E >= 5]
    g = (B.groupby(["l2", "band"]).agg(n=("city", "nunique"), O=("O", "sum"), E=("E", "sum"), V=("V", "sum"),
                                         above=("ratio", lambda r: (r > 1).mean()),
                                         z_gt2=("z", lambda z: (z > 2).mean()),
                                         z_lt2=("z", lambda z: (z < -2).mean())).reset_index())
    g["pooled_ratio"] = g.O / g.E
    g["z_pooled"] = (g.O - g.E) / np.sqrt(g.V)
    g = g[g.n >= 15]
    g.to_csv(os.path.join(rd, "_bands_consistency.csv"), index=False)
    c = g[g.band == "corner"].sort_values("pooled_ratio")
    lines = [f"{len(S)} cities; segment ends at junctions {S.share_segment_ends_junction.median():.2f}"
             f" ({S.share_segment_ends_junction.min():.2f}-{S.share_segment_ends_junction.max():.2f});"
             f" junctions inside segments {S.share_junctions_interior.median():.3f}",
             f"sites: corner {S.share_sites_corner.median():.2f}, near {S.share_sites_near.median():.2f},"
             f" mid {S.share_sites_mid.median():.2f}",
             f"positional information (bits): obs {S.I_pos.median():.4f}, N2 {S.I_pos_N2.median():.4f},"
             f" N1 {S.I_pos_N1.median():.4f}; order part > 0 in {(S.pos_order_info > 0).sum()}/{len(S)}"]
    if "pos_vs_adj" in S:
        lines.append(f"positional order information relative to adjacency order information: median"
                     f" {S.pos_vs_adj.median():.2f}")
    lines.append("CORNER (< %g m), highest:" % a.corner)
    lines.append(c.tail(12)[["l2", "n", "pooled_ratio", "above", "z_pooled"]].round(2).to_string(index=False))
    lines.append("CORNER, lowest (mid-block types):")
    lines.append(c.head(12)[["l2", "n", "pooled_ratio", "above", "z_pooled"]].round(2).to_string(index=False))
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(rd, "_report.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cities", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--input", default="data/input/city_v2")
    ap.add_argument("--chains", default="data/output/revision/chains")
    ap.add_argument("--config", default="main")
    ap.add_argument("--out", default="data/output/revision/junctions")
    ap.add_argument("--seq-out", dest="seq_out", default="data/output/revision/sequence")
    ap.add_argument("--R", type=float, default=3.0)
    ap.add_argument("--corner", type=float, default=15.0)
    ap.add_argument("--near", type=float, default=30.0)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--time-limit", dest="time_limit", type=float, default=None)
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a)
        return
    root = os.path.join(a.chains, a.config)
    cities = sorted(c for c in os.listdir(root) if c in REGION) if a.all else a.cities
    t0 = time.time()
    for c in cities:
        if a.time_limit and time.time() - t0 > a.time_limit:
            print("time limit reached; re-run to continue", flush=True)
            break
        try:
            analyse_city(c, a)
        except Exception as e:
            print(f"FAILED {c}: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
