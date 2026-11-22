"""
Step s20 - where repeated sequences occur (the original Fig. 2c, redone on v2).

Unit: sites. POIs within R m of the first POI of a site (default 3 m, as in s04-s08,
seqlib.make_sites) are merged into one site labelled with its most common level-2
category; --R 0 keeps every POI as its own site (the POI-level version). At POI level
most long repeated sequences were one multi-tenant building (many POIs at one address),
which is why the main version works on sites.

A street holds a repeated sequence of length L when L consecutive sites on it form a
sequence of level-2 categories that also occurs on at least one other street of the
same city. This is the definition behind the decay curves (s02) and behind the
original Fig. 2c, which mapped such streets for L = 3, 6 and 10 in five cities.

For every city and L the script reports
  * how many streets hold a repeated sequence, observed and under the two null
    models (N1: labels shuffled across the city; N2: order shuffled within each
    street), mean of --reps shuffles;
  * what the repeated sequences are made of: share with a single category and share
    with at most two categories;
  * how long they are on the ground: median distance along the street from the first
    to the last site of the sequence;
  * how central they are: distance from the POI peak (densest 1-km cell of POIs) of
    the streets that hold them, compared with all streets that have >= L sites (the
    streets that could hold such a sequence at all).

The figure has one row per L and one column per city (whole study area). Streets
holding a repeated sequence are coloured by the domain that most of the sequence's
sites belong to; for L >= 6 they are also marked with a circle so that single streets
stay visible at city scale.

Usage
  python code/s20_repeat_maps.py                         # Cairo, London, New York,
                                                             # Sao Paulo, Tokyo + figure
  python code/s20_repeat_maps.py --all --stats-only      # statistics for every city
  python code/s20_repeat_maps.py mexico_city seoul lagos # any cities
  python code/s20_repeat_maps.py --R 0                   # POI level (no merging)
Output goes to data/output/revision/repeat_maps_R<R>/ unless --out is given.
"""
import argparse
import os
import sys
import time
import zlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seqlib as sq  # noqa: E402
from regions import REGION  # noqa: E402
from s19_street_maps import (BASE, COLORS, GROUP_OF_L1, INK, INK2, LABELS,  # noqa: E402
                             SURFACE, display_name, first_existing, hide_axes, read_geo)

ORIGINAL_FIVE = ["cairo", "london", "new_york", "sao_paulo", "tokyo"]
LENGTHS = (3, 6, 10)
P_HASH = np.uint64(1000003)
GROUP_ORDER = ["food", "shopping", "business", "other"]
# road classes drawn as the background network (footways, service roads etc. left out)
BASE_CLASSES = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified",
                "residential", "living_street", "pedestrian"}


def as_lines(geoms):
    """Coordinate arrays of all line parts, for a LineCollection (much faster than
    GeoDataFrame.plot for hundreds of thousands of segments)."""
    parts = shapely.get_parts(np.asarray(geoms, dtype=object))
    coords, idx = shapely.get_coordinates(parts, return_index=True)
    if not len(coords):
        return []
    return np.split(coords, np.flatnonzero(np.diff(idx)) + 1)


def repeated_windows(codes, cid, L):
    """Windows of L consecutive sites (within one street) whose category sequence also
    occurs on another street. Returns (window start positions, street index of each);
    one entry per distinct (sequence, street) pair."""
    m = len(codes) - L + 1
    if m <= 0:
        return np.array([], np.int64), np.array([], np.int64)
    s = codes.astype(np.uint64) + np.uint64(1)
    h = np.zeros(m, np.uint64)
    for j in range(L):
        h = h * P_HASH + s[j:j + m]
    idx = np.flatnonzero(cid[:m] == cid[L - 1:])
    hv, cv = h[idx], cid[idx]
    o = np.lexsort((idx, cv, hv))                    # first window of each pair kept
    hv, cv, iv = hv[o], cv[o], idx[o]
    keep = np.r_[True, (hv[1:] != hv[:-1]) | (cv[1:] != cv[:-1])]
    hv, cv, iv = hv[keep], cv[keep], iv[keep]
    _, inv, cnt = np.unique(hv, return_inverse=True, return_counts=True)
    rep = cnt[inv] >= 2
    return iv[rep], cv[rep]


def n_streets(codes, cid, L):
    return len(np.unique(repeated_windows(codes, cid, L)[1]))


def city_repeats(city, a):
    t0 = time.time()
    rng = np.random.default_rng([a.seed, zlib.crc32(city.encode())])
    po = sq.load_pois(os.path.join(a.chains, a.config), city)
    _, sites = sq.make_sites(po, a.R)
    cid = sites.cid.values.astype(np.int64)
    codes = pd.factorize(sites.l2.values)[0].astype(np.int64)
    grp = sites.l1.map(GROUP_OF_L1).fillna("other")
    gcode = grp.map({g: i for i, g in enumerate(GROUP_ORDER)}).values.astype(np.int64)
    xs = sites.x.values
    n_st = int(po.cid.max()) + 1
    street_ids = po.drop_duplicates("cid").street_id.values      # cid increases along rows
    nsite = np.bincount(cid, minlength=n_st)
    npoi = np.bincount(po.cid.values, minlength=n_st)

    # street midpoints and the POI peak
    seg_path = first_existing(os.path.join(a.input, city, f"{city}_segments_clipped.geoparquet"),
                              os.path.join(a.input, city, f"{city}_segments_slim.parquet"))
    segs = read_geo(seg_path)
    if segs.crs is None:
        segs = segs.set_crs(4326)
    keep_cols = ["id", "class", "geometry"] if "class" in segs.columns else ["id", "geometry"]
    segs = segs.to_crs(segs.to_crs(4326).estimate_utm_crs())[keep_cols]
    geom = segs.drop_duplicates("id").set_index("id").geometry
    g_ch = geom.reindex(street_ids)
    ok = g_ch.notna().values & ~g_ch.is_empty.values
    mid = np.full((n_st, 2), np.nan)
    mp = shapely.line_interpolate_point(g_ch.values[ok], 0.5, normalized=True)
    mid[ok] = np.column_stack([shapely.get_x(mp), shapely.get_y(mp)])
    w = npoi[ok]
    x0, y0 = np.nanmin(mid[ok, 0]), np.nanmin(mid[ok, 1])
    nx = max(int(np.ceil((np.nanmax(mid[ok, 0]) - x0) / 1000)), 1)
    ny = max(int(np.ceil((np.nanmax(mid[ok, 1]) - y0) / 1000)), 1)
    H, xe, ye = np.histogram2d(mid[ok, 0], mid[ok, 1], bins=[nx, ny],
                               range=[[x0, x0 + nx * 1000], [y0, y0 + ny * 1000]], weights=w)
    i, j = np.unravel_index(H.argmax(), H.shape)
    centre = (xe[i] + 500, ye[j] + 500)
    dist_km = np.hypot(mid[:, 0] - centre[0], mid[:, 1] - centre[1]) / 1000

    rows, flags = [], {}
    for L in LENGTHS:
        starts, streets = repeated_windows(codes, cid, L)
        st = np.unique(streets)
        W = np.lib.stride_tricks.sliding_window_view(codes, L)[starts] if len(starts) else \
            np.zeros((0, L), np.int64)
        nd = 1 + (np.diff(np.sort(W, axis=1), axis=1) != 0).sum(axis=1)
        # domain of each street's first repeated sequence: the group most of its POIs are in
        G = np.lib.stride_tricks.sliding_window_view(gcode, L)[starts] if len(starts) else \
            np.zeros((0, L), np.int64)
        maj = np.stack([(G == k).sum(axis=1) for k in range(4)], axis=1).argmax(axis=1) \
            if len(G) else np.array([], np.int64)
        first = pd.Series(maj).groupby(streets).first() if len(starts) else pd.Series(dtype=int)
        flags[L] = pd.Series(first.values, index=street_ids[first.index.values])
        n1 = np.mean([n_streets(rng.permutation(codes), cid, L) for _ in range(a.reps)])
        n2 = np.mean([n_streets(sq.shuffle_street(codes, cid, rng), cid, L) for _ in range(a.reps)])
        span = xs[starts + L - 1] - xs[starts] if len(starts) else np.array([])
        elig = nsite >= L
        d_rep, d_elig = dist_km[st], dist_km[elig]
        rows.append(dict(
            city=city, R=a.R, L=L, pois=len(po), sites=len(sites),
            streets_eligible=int(elig.sum()), streets_repeat=len(st),
            streets_repeat_N1=float(n1), streets_repeat_N2=float(n2),
            share_single_category=float((nd == 1).mean()) if len(nd) else np.nan,
            share_le2_categories=float((nd <= 2).mean()) if len(nd) else np.nan,
            median_span_m=float(np.median(span)) if len(span) else np.nan,
            share_span_le10m=float(np.mean(span <= 10)) if len(span) else np.nan,
            **{f"share_domain_{g}": float(np.mean(maj == k)) if len(maj) else np.nan
               for k, g in enumerate(GROUP_ORDER)},
            median_km_repeat=float(np.nanmedian(d_rep)) if len(st) else np.nan,
            median_km_eligible=float(np.nanmedian(d_elig)) if elig.any() else np.nan,
            within2km_repeat=float(np.nanmean(d_rep <= 2)) if len(st) else np.nan,
            within2km_eligible=float(np.nanmean(d_elig <= 2)) if elig.any() else np.nan))
    print(f"{city}: " + ", ".join(f"L{r['L']} {r['streets_repeat']:,} "
                                  f"(N1 {r['streets_repeat_N1']:,.0f})" for r in rows)
          + f" | {time.time() - t0:.0f} s", flush=True)
    return rows, segs, flags


def draw_figure(results, a, out):
    unit = "sites" if a.R > 0 else "POIs"
    cities = list(results)
    ncol, nrow = len(cities), len(LENGTHS)
    pw, gap, legend_h, top_h, label_w = 3.2, 0.45, 0.9, 0.45, 0.45   # inches
    W, Ht = label_w + ncol * pw, legend_h + nrow * (pw + gap) + top_h
    fig = plt.figure(figsize=(W, Ht), facecolor=SURFACE)
    side = pw - 0.1
    for c_i, city in enumerate(cities):
        stats, segs, flags = results[city]
        bounds = segs.total_bounds
        base = segs[segs["class"].isin(BASE_CLASSES)] if "class" in segs.columns else segs
        base_lines = as_lines(base.geometry.values)
        for r_i, L in enumerate(LENGTHS):
            x_in = label_w + c_i * pw + 0.05
            y_in = legend_h + (nrow - 1 - r_i) * (pw + gap) + gap
            left, bottom = x_in / W, y_in / Ht
            ax = fig.add_axes([left, bottom, side / W, side / Ht])
            ax.add_collection(LineCollection(base_lines, colors=BASE, linewidths=0.15))
            f = flags[L]
            hit = segs[segs.id.isin(f.index)].drop_duplicates("id").copy()
            hit["grp"] = f.reindex(hit.id.values).values
            for k, g in enumerate(GROUP_ORDER):
                part = hit[hit.grp == k]
                if len(part):
                    ax.add_collection(LineCollection(as_lines(part.geometry.values),
                                                     colors=COLORS[g],
                                                     linewidths=0.35 if L == 3 else 0.9))
                    if L >= 6:
                        mp = shapely.line_interpolate_point(part.geometry.values, 0.5,
                                                            normalized=True)
                        ax.scatter(shapely.get_x(mp), shapely.get_y(mp), s=14 if L == 6 else 22,
                                   facecolor="none", edgecolor=COLORS[g], lw=0.7, zorder=4)
            ax.set_xlim(bounds[0], bounds[2])
            ax.set_ylim(bounds[1], bounds[3])
            ax.set_aspect("equal", adjustable="datalim")
            hide_axes(ax)
            if r_i == 0:   # 10 km scale bar, bottom right of the study area
                halo = [pe.withStroke(linewidth=3, foreground=SURFACE)]
                xb = bounds[2] - 0.04 * (bounds[2] - bounds[0]) - 10000
                yb = bounds[1] + 0.03 * (bounds[3] - bounds[1])
                ax.plot([xb, xb + 10000], [yb, yb], color=INK, lw=1.6, solid_capstyle="butt",
                        zorder=6, path_effects=halo)
                ax.text(xb + 5000, yb + 0.012 * (bounds[3] - bounds[1]), "10 km", ha="center",
                        va="bottom", fontsize=7, color=INK, zorder=6, path_effects=halo)
            s = next(x for x in stats if x["L"] == L)
            fig.text(left, (y_in - 0.06) / Ht, f"{s['streets_repeat']:,} streets\nshuffled: within street "
                     f"{s['streets_repeat_N2']:,.0f}, city-wide {s['streets_repeat_N1']:,.0f}", ha="left",
                     va="top", fontsize=8, color=INK2, linespacing=1.15)
            if r_i == 0:
                fig.text(left, (y_in + side + 0.08) / Ht, display_name(city),
                         ha="left", va="bottom", fontsize=11, fontweight="bold", color=INK)
            if c_i == 0:
                fig.text(0.22 / W, (y_in + side / 2) / Ht, f"sequence of {L} {unit}",
                         rotation=90, ha="center", va="center", fontsize=10, color=INK)
    handles = [Line2D([], [], color=COLORS[g], lw=2.5, label=LABELS[g]) for g in GROUP_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9,
               labelcolor=INK2, bbox_to_anchor=(0.5, 0.05 / Ht),
               title=f"Streets holding a sequence of L {unit} that recurs on another street, "
                     f"coloured by the domain of most of its {unit}\n(circles mark streets for L ≥ 6"
                     + (f"; POIs within {a.R:g} m merged into one site)" if a.R > 0 else ")"),
               title_fontsize=9)
    fig.savefig(out, dpi=a.dpi, facecolor=SURFACE)
    plt.close(fig)
    print("saved", out)


def summarise(df):
    """Short cross-city summary printed at the end of the run."""
    for L in LENGTHS:
        d = df[df.L == L]
        if not len(d):
            continue
        print(f"\nL = {L}: {len(d)} cities; streets with a repeat, median "
              f"{d.streets_repeat.median():,.0f} (N2 {d.streets_repeat_N2.median():,.0f}, "
              f"N1 {d.streets_repeat_N1.median():,.0f}); cities with none under N1: "
              f"{int((d.streets_repeat_N1 == 0).sum())}")
        print(f"  sequences with <= 2 categories: median {d.share_le2_categories.median():.0%};"
              f" single category: {d.share_single_category.median():.0%}; span along the street:"
              f" median {d.median_span_m.median():.0f} m")
        e = d[d.streets_repeat >= 10]
        if len(e):
            print(f"  cities with >= 10 such streets: {len(e)}. Closer to the POI peak than "
                  f"streets with >= {L} sites in {int((e.median_km_repeat < e.median_km_eligible).sum())}"
                  f" (median {e.median_km_repeat.median():.1f} vs {e.median_km_eligible.median():.1f}"
                  f" km); more often within 2 km in "
                  f"{int((e.within2km_repeat > e.within2km_eligible).sum())} "
                  f"({e.within2km_repeat.median():.0%} vs {e.within2km_eligible.median():.0%})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cities", nargs="*")
    ap.add_argument("--all", action="store_true", help="every city with chains")
    ap.add_argument("--stats-only", action="store_true", help="no figure")
    ap.add_argument("--input", default="data/input/city_v2")
    ap.add_argument("--chains", default="data/output/revision/chains")
    ap.add_argument("--config", default="main")
    ap.add_argument("--out", default=None, help="default data/output/revision/repeat_maps_R<R>")
    ap.add_argument("--R", type=float, default=3.0,
                    help="POIs within R m are merged into one site (0 = every POI)")
    ap.add_argument("--reps", type=int, default=5, help="shuffles per null model")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()
    a.out = a.out or f"data/output/revision/repeat_maps_R{a.R:g}"
    root = os.path.join(a.chains, a.config)
    if a.all:
        cities = sorted(c for c in os.listdir(root) if c in REGION)
    else:
        cities = a.cities or ORIGINAL_FIVE
    os.makedirs(a.out, exist_ok=True)
    results, rows = {}, []
    for c in cities:
        try:
            st, segs, flags = city_repeats(c, a)
        except Exception as e:
            print(f"FAILED {c}: {type(e).__name__}: {e}", flush=True)
            continue
        rows += st
        if not a.stats_only:
            results[c] = (st, segs, flags)
    name = "repeat_stats_all.csv" if a.all else "repeat_stats.csv"
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, name), index=False)
    print("saved", os.path.join(a.out, name))
    summarise(df)
    if results:
        tag = "_".join(results) if len(results) <= 5 else f"{len(results)}cities"
        draw_figure(results, a, os.path.join(a.out, f"repeat_maps_{tag}.png"))


if __name__ == "__main__":
    main()
