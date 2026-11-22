"""
Step s19 - street maps of like-with-like runs (Supplementary figures).

Unit: sites. POIs within R m of the first POI of a site (default 3 m, the same rule as
s04-s08, seqlib.make_sites) are merged into one site, labelled with its most common
level-2 category; --R 0 keeps every POI as its own site (the POI-level maps).

For every street segment we find its longest run of consecutive SITES with the same
level-2 category (e.g. restaurant | restaurant | restaurant). Runs of >= 3 are drawn in
the colour of their functional domain over the whole street segment (block). On
segments longer than 300 m (arterials, park paths) only the stretch the run occupies
is drawn (its first to its last site, plus 25 m on each side), so that one short run
does not colour a long road:

    run of >= 3 identical categories   blue   food & drink
                                       orange shopping
                                       green  business & professional services
                                       dark grey  any other domain
    street with >= 3 sites             light grey (under any run)
    fewer than 3 sites                 base network only

Civic places (worship, education, parks and sport, community and government) are
shown as small open dots at their position along the street.

Each city gets one PNG with an overview of the whole study area and a zoom window
(default 4 x 4 km): the square, inside the study area, that holds the most POIs.
The window is chosen by POI count only, not by runs, so it does not select for the
pattern being shown. The panel text compares the share of streets that contain such
a run with the share expected if the site labels were shuffled within each street
(N2: same composition, random order) and across the city (N1), 50 shuffles each,
seeded per city.

Composite supplementary pages (zoom windows only, grouped by region) are written
to <out>/SI_street_maps_page<k>.png. Panels are pasted at their native resolution,
so every panel on a page has the same size and alignment.

Usage
  python code/s19_street_maps.py --all                 # sites, R = 3 m -> maps_R3
  python code/s19_street_maps.py london tokyo lagos --zoom-km 3
  # looser variant: runs of >= 3 sites in the same level-1 domain (e.g. any food & drink)
  python code/s19_street_maps.py --all --level l1      # -> maps_R3_l1
  # POI level (no merging), as in the first version of these maps
  python code/s19_street_maps.py --all --R 0           # -> maps_R0
"""
import argparse
import io
import logging
import os
import sys
import time

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
import zlib
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seqlib as sq  # noqa: E402
from regions import REGION  # noqa: E402

# the overview maps widen their limits to fill the panel ('datalim'); matplotlib logs
# a harmless notice about this for every city
logging.getLogger("matplotlib.axes._base").setLevel(logging.ERROR)

INK, INK2, MUTED, SURFACE = "#0b0b0b", "#52514e", "#898781", "#fcfcfb"
BASE, MIXED, OTHER, CIVIC = "#e6e5df", "#a9a8a1", "#6f6e69", "#2b2a28"
COLORS = {"food": "#2a78d6", "shopping": "#eb6834", "business": "#1baf7a", "other": OTHER}
LABELS = {"food": "food & drink", "shopping": "shopping",
          "business": "business & professional services", "other": "other domains"}

# level-1 domains in the 2026 Overture taxonomy and (second name) the pre-2026 one
GROUP_OF_L1 = {
    "food_and_drink": "food", "eat_and_drink": "food",
    "shopping": "shopping", "retail": "shopping",
    "services_and_business": "business", "professional_services": "business",
    "business_to_business": "business", "financial_service": "business",
    "real_estate": "business", "private_establishments_and_corporates": "business",
}
# civic places = the categories that most consistently sit among other domains (Fig. C);
# names from the 2026 Overture taxonomy, plus a few pre-2026 equivalents
CIVIC_L2 = {"place_of_worship", "religious_organization", "place_of_learning",
            "educational_facility", "library", "park", "sport_or_fitness_facility",
            "sport_or_recreation_club", "sport_league", "museum", "cultural_center",
            "social_or_community_service", "public_facility",
            # pre-2026 names
            "church_cathedral", "mosque", "synagogue", "buddhist_temple", "hindu_temple",
            "school", "college_university", "community_services_non_profits"}
REGION_ORDER = ["North America", "Europe", "Latin America", "Africa", "Asia"]
PANEL_IN = (4.0, 4.6)                                    # panel size in inches (w, h)
SUBREGION_LABEL = {"SE Asia": "Southeast Asia"}          # label shown on each panel
DISPLAY_NAME = {"sao_paulo": "São Paulo", "medellin": "Medellín",
                "dar_es_salaam": "Dar es Salaam", "kochi_japan": "Kochi, Japan",
                "cambridge_uk": "Cambridge, UK"}


def display_name(city):
    return DISPLAY_NAME.get(city, city.replace("_", " ").title())


def region_label(city):
    cont, sub = REGION.get(city, ("", ""))
    if cont in ("Asia", "Africa"):          # subregions differ a lot within these two
        return SUBREGION_LABEL.get(sub, sub)
    return cont


def zoom_window(xy, bounds, size_m, cell=250.0):
    """Square of side size_m, kept inside bounds, that holds the most points in xy.

    Points are binned on a cell x cell grid and every window position on that grid is
    scored with a summed-area table. If the study area is narrower than the window in
    one direction, the window is centred on the study area in that direction.
    """
    x0, y0, x1, y1 = bounds
    k = max(int(round(size_m / cell)), 1)
    nx = max(int(np.ceil((x1 - x0) / cell)), 1)
    ny = max(int(np.ceil((y1 - y0) / cell)), 1)
    H, _, _ = np.histogram2d(xy[:, 0], xy[:, 1], bins=[nx, ny],
                             range=[[x0, x0 + nx * cell], [y0, y0 + ny * cell]])
    C = np.zeros((nx + 1, ny + 1))
    C[1:, 1:] = H.cumsum(0).cumsum(1)
    kx, ky = min(k, nx), min(k, ny)
    S = C[kx:, ky:] - C[:-kx, ky:] - C[kx:, :-ky] + C[:-kx, :-ky]
    i, j = np.unravel_index(S.argmax(), S.shape)

    def place(start, lo, hi):
        if hi - lo <= size_m:                 # study area narrower than the window
            return (lo + hi) / 2 - size_m / 2
        return min(max(start, lo), hi - size_m)

    wx = place(x0 + i * cell, x0, x1)
    wy = place(y0 + j * cell, y0, y1)
    return (wx, wy, wx + size_m, wy + size_m)


def run_stretches(geoms, p0, p1, pad_m, k=16):
    """Part of each line from normalised position p0 to p1, widened by pad_m metres on
    each side (clipped to the line), approximated by k points."""
    L = shapely.length(geoms)
    d0 = np.clip(p0 * L - pad_m, 0, L)
    d1 = np.clip(p1 * L + pad_m, 0, L)
    t = np.linspace(0.0, 1.0, k)
    dist = (d0[:, None] + (d1 - d0)[:, None] * t[None, :]).ravel()
    pts = shapely.line_interpolate_point(np.repeat(geoms, k), dist)
    xy = np.column_stack([shapely.get_x(pts), shapely.get_y(pts)])
    return shapely.linestrings(xy, indices=np.repeat(np.arange(len(geoms)), k))


def run_word(a):
    return "same-category" if a.level == "l2" else "same-domain"


def unit(a):
    return "sites" if a.R > 0 else "POIs"


def hide_axes(ax):
    """Axis off, and no hidden tick offset text that could push the title up."""
    ax.set_axis_off()
    ax.xaxis.set_visible(False)
    ax.yaxis.set_visible(False)


def read_geo(path):
    try:
        return gpd.read_parquet(path)
    except ValueError:
        df = pd.read_parquet(path)
        return gpd.GeoDataFrame(df, geometry=shapely.from_wkb(df["geometry"].values), crs=4326)


def first_existing(*paths):
    for p in paths:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(paths[0])


def longest_runs(sites, level="l2"):
    """Longest run of consecutive sites with the same label (level 'l2' or 'l1') on every
    street (indexed by cid), with the index of its first site in the site table. Ties go
    to the run nearest the start of the street. Also returns the street index and label
    code of every site."""
    cid = sites.cid.values.astype(np.int64)
    codes = pd.factorize(sites[level].values)[0].astype(np.int64)
    new = np.r_[True, (cid[1:] != cid[:-1]) | (codes[1:] != codes[:-1])]
    run_id = np.cumsum(new) - 1
    runs = pd.DataFrame({"cid": cid[new], "len": np.bincount(run_id), "start": np.flatnonzero(new)})
    best = runs.sort_values(["cid", "len"], ascending=[True, False],
                            kind="mergesort").drop_duplicates("cid")
    best["l1"] = sites.l1.values[best.start.values]
    return best.set_index("cid"), cid, codes


def share_with_run(cid, codes, n_streets, min_run=3):
    new = np.r_[True, (cid[1:] != cid[:-1]) | (codes[1:] != codes[:-1])]
    run_id = np.cumsum(new) - 1
    lens = np.bincount(run_id)
    has = np.zeros(n_streets, bool)
    has[cid[new][lens >= min_run]] = True
    return has


def city_map(city, a):
    t0 = time.time()
    # seeded per city, so a city's numbers do not depend on which other cities are run
    rng = np.random.default_rng([a.seed, zlib.crc32(city.encode())])
    seg_path = first_existing(os.path.join(a.input, city, f"{city}_segments_clipped.geoparquet"),
                              os.path.join(a.input, city, f"{city}_segments_slim.parquet"))
    segs = read_geo(seg_path)
    if segs.crs is None:
        segs = segs.set_crs(4326)
    utm = segs.to_crs(4326).estimate_utm_crs()
    segs = segs.to_crs(utm)[["id", "class", "geometry"]]
    po = sq.load_pois(os.path.join(a.chains, a.config), city)
    _, sites = sq.make_sites(po, a.R)
    n_st = int(po.cid.max()) + 1
    first = po.drop_duplicates("cid")                       # cid increases along the rows
    street_ids = first.street_id.values
    slen = first.street_length_m.values.astype(float)
    n_sites = np.bincount(sites.cid.values, minlength=n_st)

    # ---- classify streets by their longest run of identical site labels
    best, cid, codes = longest_runs(sites, a.level)
    kmin = a.min_run
    run_len = best["len"].reindex(range(n_st)).fillna(0).values.astype(int)
    run_start = best["start"].reindex(range(n_st)).fillna(0).values.astype(int)
    run_grp = best["l1"].reindex(range(n_st)).map(GROUP_OF_L1).fillna("other").values
    group = np.where(run_len >= kmin, run_grp, np.where(n_sites >= 3, "mixed", "few"))
    # observed vs shuffled share of streets (>= 3 sites) holding a run of >= kmin
    elig = n_sites >= 3
    obs = share_with_run(cid, codes, n_st, kmin)[elig].mean()
    rnd1 = np.mean([share_with_run(cid, sq.shuffle_city(codes, rng), n_st, kmin)[elig].mean()
                    for _ in range(a.shuffles)])
    rnd2 = np.mean([share_with_run(cid, sq.shuffle_street(codes, cid, rng), n_st, kmin)[elig].mean()
                    for _ in range(a.shuffles)])
    is_run = run_len >= kmin
    run_dom = pd.Series(group[is_run]).value_counts(normalize=True)

    g = segs.merge(pd.DataFrame({"street_id": street_ids, "group": group}), left_on="id",
                   right_on="street_id", how="left")
    g["group"] = g["group"].fillna("none")

    # ---- stretch of street occupied by each run: first to last site of the run, +/- pad
    k = np.flatnonzero(is_run)
    xs = sites.x.values
    with np.errstate(divide="ignore", invalid="ignore"):
        p0 = np.clip(xs[run_start[k]] / slen[k], 0, 1)
        p1 = np.clip(xs[run_start[k] + run_len[k] - 1] / slen[k], 0, 1)
    rs = pd.DataFrame({"id": street_ids[k], "group": group[k], "p0": p0, "p1": p1})
    rs = segs[["id", "geometry"]].merge(rs, on="id")
    rs = rs[rs.geometry.notna() & ~rs.geometry.is_empty & np.isfinite(rs.p0) & np.isfinite(rs.p1)]
    geoms = rs.geometry.values
    part = run_stretches(geoms, rs.p0.values, rs.p1.values, a.pad_m)
    drawn = np.where(shapely.length(geoms) <= a.full_m, geoms, part)   # whole block if short
    stretches = gpd.GeoDataFrame(rs[["group"]].reset_index(drop=True), geometry=drawn,
                                 crs=segs.crs)

    # ---- every POI placed on its street centre line (civic ones are drawn as dots)
    on = po.merge(segs[["id", "geometry"]], left_on="street_id", right_on="id")
    pts = shapely.line_interpolate_point(on.geometry.values, on.pos.values, normalized=True)
    xy = np.column_stack([shapely.get_x(pts), shapely.get_y(pts)])
    ok = np.isfinite(xy).all(axis=1)
    is_civic = (on.l2.isin(CIVIC_L2) | on.category.isin(CIVIC_L2)).values
    civ_xy = xy[ok & is_civic]

    # ---- zoom window: the square inside the study area that holds the most POIs
    side = a.zoom_km * 1000
    win = zoom_window(xy[ok], segs.total_bounds, side)

    stats = dict(city=city, R=a.R, pois=len(po), sites=len(sites), streets_ge3=int(elig.sum()),
                 share_run_obs=float(obs), share_run_N2=float(rnd2), share_run_N1=float(rnd1),
                 ratio_N2=float(obs / rnd2) if rnd2 > 0 else np.nan,
                 ratio_N1=float(obs / rnd1) if rnd1 > 0 else np.nan,
                 n_shuffles=a.shuffles, level=a.level, min_run=kmin,
                 **{f"run_share_{k}": float(run_dom.get(k, 0)) for k in COLORS},
                 window_x0=float(win[0]), window_y0=float(win[1]), window_km=a.zoom_km,
                 utm_crs=str(utm))

    def draw(ax, bounds, zoom):
        sub = g.cx[bounds[0]:bounds[2], bounds[1]:bounds[3]] if zoom else g
        st = stretches.cx[bounds[0]:bounds[2], bounds[1]:bounds[3]] if zoom else stretches
        lw = (0.35, 0.9, 2.0) if zoom else (0.12, 0.25, 0.6)
        sub[sub.group.isin(["none", "few"])].plot(ax=ax, color=BASE, linewidth=lw[0])
        sub[~sub.group.isin(["none", "few"])].plot(ax=ax, color=MIXED, linewidth=lw[1])
        for k in ("other", "business", "shopping", "food"):
            part = st[st.group == k]
            if len(part):
                part.plot(ax=ax, color=COLORS[k], linewidth=lw[2] * (0.8 if k == "other" else 1))
        if zoom and len(civ_xy):
            m = ((civ_xy[:, 0] > bounds[0]) & (civ_xy[:, 0] < bounds[2]) &
                 (civ_xy[:, 1] > bounds[1]) & (civ_xy[:, 1] < bounds[3]))
            ax.scatter(civ_xy[m, 0], civ_xy[m, 1], s=3.5, facecolor=SURFACE, edgecolor=CIVIC,
                       lw=0.6, zorder=5)
        ax.set_xlim(bounds[0], bounds[2])
        ax.set_ylim(bounds[1], bounds[3])
        # zoom: exact square window; overview: keep the box, widen the limits instead,
        # so the two titles of the per-city figure sit at the same height
        ax.set_aspect("equal", adjustable="box" if zoom else "datalim")
        hide_axes(ax)
        if zoom:   # 1 km scale bar, bottom right
            halo = [pe.withStroke(linewidth=3, foreground=SURFACE)]
            xb = bounds[2] - 0.06 * (bounds[2] - bounds[0]) - 1000
            yb = bounds[1] + 0.04 * (bounds[3] - bounds[1])
            ax.plot([xb, xb + 1000], [yb, yb], color=INK, lw=2, solid_capstyle="butt", zorder=6,
                    path_effects=halo)
            ax.text(xb + 500, yb + 0.015 * (bounds[3] - bounds[1]), "1 km", ha="center",
                    va="bottom", fontsize=7, color=INK, zorder=6, path_effects=halo)

    name = display_name(city)
    u = unit(a)
    txt = (f"streets with ≥ 3 {u}: {stats['streets_ge3']:,}\n"
           f"with a run of ≥ {kmin} {run_word(a)} {u}: {obs:.1%}\n"
           f"labels shuffled within each street: {rnd2:.1%}; across the city: {rnd1:.1%}")

    # per-city figure: overview + zoom
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.6), facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [1, 1]})
    draw(axes[0], segs.total_bounds, False)
    axes[0].add_patch(plt.Rectangle((win[0], win[1]), side, side, fill=False, ec=INK, lw=1))
    axes[0].set_title(f"{name}: whole study area", loc="left", fontsize=11, color=INK,
                      fontweight="bold")
    draw(axes[1], win, True)
    axes[1].set_title(f"{a.zoom_km:g} x {a.zoom_km:g} km window holding the most POIs",
                      loc="left", fontsize=10, color=INK2)
    axes[1].text(0.01, -0.02, txt, transform=axes[1].transAxes, va="top", fontsize=8.5,
                 color=INK2)
    handles = [Line2D([], [], color=COLORS[d], lw=3,
                      label=f"run of ≥ {kmin} {run_word(a)} {u}: {LABELS[d]}")
               for d in ("food", "shopping", "business", "other")]
    handles += [Line2D([], [], color=MIXED, lw=2, label=f"street with ≥ 3 {u}"),
                Line2D([], [], color=CIVIC, marker="o", ms=4, lw=0, markerfacecolor=SURFACE,
                       label="civic place (worship, school, library, park, sport, community)")]
    fig.legend(handles=handles, loc="lower left", ncol=2, frameon=False, fontsize=8.5,
               labelcolor=INK2, bbox_to_anchor=(0.02, -0.02))
    fig.subplots_adjust(bottom=0.16, wspace=0.04)
    out_city = os.path.join(a.out, f"{city}_street_map.png")
    fig.savefig(out_city, dpi=a.dpi, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)

    # zoom-only panel for the composite pages. Fixed layout: a square map axes and all
    # text at fixed figure positions, so every panel is identical in size and alignment.
    pw, ph = PANEL_IN
    fig = plt.figure(figsize=PANEL_IN, facecolor=SURFACE)
    left, side_in = 0.02, 0.96 * pw
    bottom = 0.085
    ax = fig.add_axes([left, bottom, side_in / pw, side_in / ph])
    draw(ax, win, True)
    top = bottom + side_in / ph
    fig.text(left, top + 0.015, name, ha="left", va="bottom", fontsize=11, color=INK,
             fontweight="bold")
    fig.text(left + side_in / pw, top + 0.015, region_label(city), ha="right", va="bottom",
             fontsize=8.5, color=MUTED)
    fig.text(left, bottom - 0.012, f"run streets {obs:.1%}\nshuffled: within street {rnd2:.1%}, "
             f"city-wide {rnd1:.1%}", ha="left", va="top", fontsize=8, color=INK2, linespacing=1.15)
    fig.savefig(os.path.join(a.out, "_panels", f"{city}.png"), dpi=a.dpi, facecolor=SURFACE)
    plt.close(fig)
    stats["seconds"] = round(time.time() - t0, 1)
    print(f"{city}: {len(po):,} POIs -> {len(sites):,} sites | run streets {obs:.1%} vs "
          f"N2 {rnd2:.1%}, N1 {rnd1:.1%} | {stats['seconds']} s", flush=True)
    return stats


def legend_strip(width_px, dpi, title, u):
    """Legend for the composite pages, rendered as an image exactly width_px wide."""
    from PIL import Image
    handles = [Line2D([], [], color=COLORS[k], lw=3, label=LABELS[k]) for k in
               ("food", "shopping", "business", "other")]
    handles += [Line2D([], [], color=MIXED, lw=2, label=f"street with ≥ 3 {u}"),
                Line2D([], [], color=CIVIC, marker="o", ms=4, lw=0, markerfacecolor=SURFACE,
                       label="civic place")]
    fig = plt.figure(figsize=(width_px / dpi, 0.75), facecolor=SURFACE)
    fig.legend(handles=handles, loc="center", ncol=6, frameon=False, fontsize=10,
               labelcolor=INK2, title=title, title_fontsize=10.5)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=SURFACE)
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    if img.width != width_px:                     # rounding of figure size to pixels
        img = img.resize((width_px, img.height))
    return img


def composite(a, per_page=20, ncol=5):
    """Paste every city panel in <out>/_panels at native resolution onto pages of ncol
    columns, ordered by region."""
    from PIL import Image
    pdir = os.path.join(a.out, "_panels")
    cities = [f[:-4] for f in os.listdir(pdir) if f.endswith(".png") and f[:-4] in REGION]
    order = sorted(cities, key=lambda c: (REGION_ORDER.index(REGION[c][0]), REGION[c][1], c))
    if not order:
        return
    pages = [order[i:i + per_page] for i in range(0, len(order), per_page)]
    pw, ph = Image.open(os.path.join(pdir, f"{order[0]}.png")).size
    merged = f" (POIs within {a.R:g} m merged into one site)" if a.R > 0 else ""
    legend = legend_strip(ncol * pw, a.dpi,
                          f"Streets holding a run of ≥ {a.min_run} {run_word(a)} {unit(a)}{merged}, "
                          f"coloured by the run's domain ({a.zoom_km:g} x {a.zoom_km:g} km window "
                          f"holding the most POIs in each city)", unit(a))
    bg = tuple(int(SURFACE[i:i + 2], 16) for i in (1, 3, 5))
    for k, page in enumerate(pages, 1):
        nrow = int(np.ceil(len(page) / ncol))
        canvas = Image.new("RGB", (ncol * pw, legend.height + nrow * ph), bg)
        canvas.paste(legend, (0, 0))
        for idx, c in enumerate(page):
            r, q = divmod(idx, ncol)
            tile = Image.open(os.path.join(pdir, f"{c}.png")).convert("RGB")
            if tile.size != (pw, ph):
                tile = tile.resize((pw, ph))
            canvas.paste(tile, (q * pw, legend.height + r * ph))
        out = os.path.join(a.out, f"SI_street_maps_page{k}.png")
        canvas.save(out, dpi=(a.dpi, a.dpi), optimize=True)
        print("saved", out, canvas.size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cities", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--input", default="data/input/city_v2")
    ap.add_argument("--chains", default="data/output/revision/chains")
    ap.add_argument("--config", default="main")
    ap.add_argument("--out", default=None,
                    help="default data/output/revision/maps_R<R>[_l1]")
    ap.add_argument("--R", type=float, default=3.0,
                    help="POIs within R m are merged into one site (0 = every POI)")
    ap.add_argument("--zoom-km", dest="zoom_km", type=float, default=4.0)
    ap.add_argument("--pad-m", dest="pad_m", type=float, default=25.0,
                    help="metres added on each side of a run drawn on a long segment")
    ap.add_argument("--full-m", dest="full_m", type=float, default=300.0,
                    help="segments up to this length are coloured whole; longer ones only "
                         "over the stretch of the run")
    ap.add_argument("--level", choices=["l2", "l1"], default="l2",
                    help="l2: identical level-2 category (main); l1: same level-1 domain")
    ap.add_argument("--min-run", dest="min_run", type=int, default=3)
    ap.add_argument("--dpi", type=int, default=220)
    ap.add_argument("--shuffles", type=int, default=50, help="N1 shuffles for the random share")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    a.out = a.out or f"data/output/revision/maps_R{a.R:g}" + ("_l1" if a.level == "l1" else "")
    root = os.path.join(a.chains, a.config)
    cities = a.cities or (sorted(c for c in os.listdir(root) if c in REGION) if a.all else [])
    if not cities:
        sys.exit("Give city names or --all")
    os.makedirs(os.path.join(a.out, "_panels"), exist_ok=True)
    rows, failed = [], []
    for c in cities:
        try:
            rows.append(city_map(c, a))
        except Exception as e:
            failed.append(c)
            print(f"FAILED {c}: {type(e).__name__}: {e}", flush=True)
    # stats: rows of the cities run now replace their old rows; other cities are kept
    stats_path = os.path.join(a.out, "street_map_stats.csv")
    new = pd.DataFrame(rows)
    if os.path.exists(stats_path) and len(new):
        old = pd.read_csv(stats_path)
        new = pd.concat([old[~old.city.isin(new.city)], new]).sort_values("city")
    if len(new):
        new.to_csv(stats_path, index=False)
    composite(a)
    if failed:
        print("FAILED cities (old panels, if any, are still used):", ", ".join(failed))


if __name__ == "__main__":
    main()
