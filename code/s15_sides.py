"""
Step s15 - the two sides of the street.

The street network is a centre-line network (Overture transportation, derived from
OpenStreetMap): a single-carriageway street is one line, so the POIs on both of its sides
are ordered along the same line. This step finds the side of every assigned POI (left or
right of its segment, in the segment's own drawing direction) and writes a side-split copy
of the chains in which each side of each segment is a street of its own:
  <out>/main/<city>/<city>_pois.parquet    as s01, street_id = '<segment id>|L' or '|R'
  <out>/main/<city>/<city>_chains.parquet  street_id, street_class, street_length_m, n_poi
  <out>/main/<city>/<city>_sides.json      share of POIs on each side, streets with POIs on
                                           both sides, POIs close to the centre line
The sequence scripts (s04, s09, s10, s11, s12) then run unchanged with --chains <out>.

Side of a POI: nearest point of its segment in local metric coordinates (equirectangular
around the city centre; the pieces around the POI's position along the segment from s01
are searched), sign of the cross product of the segment direction there and the offset to
the POI. Positions along the street (pos) are kept from s01.

Usage  python code/s15_sides.py --all [--time-limit 170]
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from regions import REGION  # noqa: E402


def parse_line(wkb):
    """Vertices (n x 2) of a LineString or MultiLineString WKB (parts concatenated)."""
    bo = "<" if wkb[0] == 1 else ">"
    gtype = struct.unpack(bo + "I", wkb[1:5])[0] % 1000
    if gtype == 2:
        n = struct.unpack(bo + "I", wkb[5:9])[0]
        return np.frombuffer(wkb, dtype=bo + "f8", count=2 * n, offset=9).reshape(n, 2)
    if gtype == 5:
        parts, off = [], 9
        for _ in range(struct.unpack(bo + "I", wkb[5:9])[0]):
            b2 = "<" if wkb[off] == 1 else ">"
            n = struct.unpack(b2 + "I", wkb[off + 5:off + 9])[0]
            parts.append(np.frombuffer(wkb, dtype=b2 + "f8", count=2 * n, offset=off + 9).reshape(n, 2))
            off += 9 + 16 * n
        return np.vstack(parts) if parts else None
    return None


def parse_point(wkb):
    bo = "<" if wkb[0] == 1 else ">"
    return struct.unpack(bo + "dd", wkb[5:21])


def side_of(line, pts):
    """Side ('L' left / 'R' right of the drawing direction) and distance of points to a line."""
    a, d = line[:-1], np.diff(line, axis=0)
    L2 = np.maximum((d ** 2).sum(1), 1e-12)
    ap = pts[:, None, :] - a[None, :, :]
    t = np.clip((ap * d[None]).sum(2) / L2[None], 0, 1)
    proj = a[None] + t[..., None] * d[None]
    off = pts[:, None, :] - proj
    dist = np.hypot(off[..., 0], off[..., 1])
    k = dist.argmin(1)
    r = np.arange(len(pts))
    dk, v = d[k], off[r, k]
    cross = dk[:, 0] * v[:, 1] - dk[:, 1] * v[:, 0]
    return np.where(cross >= 0, "L", "R"), dist[r, k]


def analyse_city(city, a):
    out_dir = os.path.join(a.out, a.config, city)
    if os.path.exists(os.path.join(out_dir, f"{city}_sides.json")) and not a.overwrite:
        return
    t0 = time.time()
    cdir = os.path.join(a.chains, a.config, city)
    po = pd.read_parquet(os.path.join(cdir, f"{city}_pois.parquet"))
    ch = pd.read_parquet(os.path.join(cdir, f"{city}_chains.parquet"),
                         columns=["street_id", "street_class", "street_length_m"])
    # POI coordinates
    pl = pq.read_table(os.path.join(a.input, city, f"{city}_place.geoparquet"), columns=["id", "geometry"])
    pl = pl.filter(pc.is_in(pl["id"], value_set=pa.array(po.poi_id.unique())))
    xy = np.array([parse_point(g) for g in pl["geometry"].to_pylist()])
    coords = pd.DataFrame({"poi_id": pl["id"].to_numpy(zero_copy_only=False), "lon": xy[:, 0], "lat": xy[:, 1]})
    coords = coords.drop_duplicates("poi_id")
    po = po.merge(coords, on="poi_id", how="left")
    lat0, lon0 = np.nanmedian(po.lat), np.nanmedian(po.lon)
    kx, ky = 111320.0 * np.cos(np.radians(lat0)), 110540.0
    po["X"], po["Y"] = (po.lon - lon0) * kx, (po.lat - lat0) * ky
    # segment geometry
    sg = pq.read_table(os.path.join(a.input, city, f"{city}_segments_clipped.geoparquet"), columns=["id", "geometry"])
    sg = sg.filter(pc.is_in(sg["id"], value_set=pa.array(po.street_id.unique())))
    sids = sg["id"].to_numpy(zero_copy_only=False)
    lines = [parse_line(w) for w in sg["geometry"].to_pylist()]
    good = [i for i, ln in enumerate(lines) if ln is not None and len(ln) >= 2]
    seg_k = {sids[i]: k for k, i in enumerate(good)}
    V = np.vstack([lines[i] for i in good])
    V = np.column_stack([(V[:, 0] - lon0) * kx, (V[:, 1] - lat0) * ky])
    nv = np.array([len(lines[i]) for i in good])
    vstart = np.r_[0, np.cumsum(nv)[:-1]]
    seg_of_v = np.repeat(np.arange(len(good)), nv)
    plen = np.r_[np.hypot(*np.diff(V, axis=0).T), 0.0]
    plen[vstart + nv - 1] = 0.0                      # no piece from a segment's last vertex
    cum = np.cumsum(plen) - plen                     # arc length at every vertex, within its segment
    cum -= np.repeat(cum[vstart], nv)
    total = cum[vstart + nv - 1]
    BIG = float(total.max() + 1e3) if len(total) else 1.0
    G = cum + seg_of_v * BIG
    side = np.full(len(po), "", dtype=object)
    dist = np.full(len(po), np.nan)
    k = po.street_id.map(seg_k)
    ok = po.X.notna().values & k.notna().values
    rows = np.flatnonzero(ok)
    kk = k.values[ok].astype(np.int64)
    s_arc = po.pos.values[ok] * total[kk]
    j = np.searchsorted(G, s_arc + kk * BIG, side="right") - 1
    lo, hi = vstart[kk], vstart[kk] + nv[kk] - 2          # valid piece starts of the segment
    P = po[["X", "Y"]].values[rows]
    best_d = np.full(len(rows), np.inf)
    best_c = np.zeros(len(rows))
    for off in (-2, -1, 0, 1, 2):                        # nearest of the pieces around pos
        jj = np.clip(j + off, lo, hi)
        a_, d_ = V[jj], V[jj + 1] - V[jj]
        L2 = np.maximum((d_ ** 2).sum(1), 1e-12)
        t = np.clip(((P - a_) * d_).sum(1) / L2, 0, 1)
        v_ = P - (a_ + t[:, None] * d_)
        dd = np.hypot(v_[:, 0], v_[:, 1])
        cr = d_[:, 0] * v_[:, 1] - d_[:, 1] * v_[:, 0]
        better = dd < best_d
        best_d[better], best_c[better] = dd[better], cr[better]
    side[rows] = np.where(best_c >= 0, "L", "R")
    dist[rows] = best_d
    po["side"] = side
    po["dist_line_m"] = dist
    found = po.side != ""
    # side-split chains
    sp = po[found].copy()
    sp["street_id"] = sp.street_id + "|" + sp.side
    keep_cols = ["poi_id", "street_id", "pos", "dist_m", "category", "l1", "l2", "confidence"]
    sp = sp.sort_values(["street_id", "pos", "poi_id"], kind="mergesort")
    nc = sp.groupby("street_id").size().rename("n_poi").reset_index()
    nc["seg"] = nc.street_id.str.rsplit("|", n=1).str[0]
    nc = nc.merge(ch.rename(columns={"street_id": "seg"}), on="seg", how="left").drop(columns="seg")
    os.makedirs(out_dir, exist_ok=True)
    sp[keep_cols].to_parquet(os.path.join(out_dir, f"{city}_pois.parquet"), index=False)
    nc[["street_id", "street_class", "street_length_m", "n_poi"]].to_parquet(
        os.path.join(out_dir, f"{city}_chains.parquet"), index=False)
    # summary
    n_seg = po[found].groupby("street_id").side.agg(lambda s: (s == "L").sum()).rename("L").to_frame()
    n_seg["n"] = po[found].groupby("street_id").size()
    n_seg["R"] = n_seg.n - n_seg.L
    big = n_seg[n_seg.n >= 4]
    summ = {"city": city, "pois": int(len(po)), "located": float(found.mean()),
            "share_left": float((po.side[found] == "L").mean()),
            "median_dist_line_m": float(np.nanmedian(dist)),
            "share_within_2m_of_line": float(np.nanmean(dist < 2)),
            "streets_ge4": int(len(big)),
            "share_streets_both_sides": float(((big.L >= 2) & (big.R >= 2)).mean()) if len(big) else None,
            "share_pois_on_two_sided_streets": float(big[(big.L >= 2) & (big.R >= 2)].n.sum() / max(big.n.sum(), 1)),
            "seconds": round(time.time() - t0, 1)}
    json.dump(summ, open(os.path.join(out_dir, f"{city}_sides.json"), "w", encoding="utf-8"), indent=1)
    print(f"{city}: located {summ['located']:.1%}, left {summ['share_left']:.1%}; streets >= 4 POIs with >= 2 on "
          f"each side {summ['share_streets_both_sides']:.1%} | {summ['seconds']} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cities", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--input", default="data/input/city_v2")
    ap.add_argument("--chains", default="data/output/revision/chains")
    ap.add_argument("--config", default="main")
    ap.add_argument("--out", default="data/output/revision/chains_sides")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--time-limit", dest="time_limit", type=float, default=None)
    a = ap.parse_args()
    root = os.path.join(a.chains, a.config)
    cities = a.cities or (sorted(c for c in os.listdir(root) if c in REGION) if a.all else [])
    if not cities:
        sys.exit("Give city names or --all")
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
