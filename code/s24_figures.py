"""
Step s24 - figures of the revised manuscript (v8 storyline: runs, seams, and who stands between functions).

Main figures
  Fig 1  reading streets as functional chains of sites: the 51 cities, a real street, the three
         null models, how seams are measured
  Fig 2  runs and seams: like functions stand together in two layers, runs are longer than pairs imply,
         different functions interleave where they meet
  Fig 3  who stands between different functions: groups and all categories, consistency across cities,
         flanks of commercial runs, corners and street ends, exact test at clear seams
  Fig 4  generalists, hidden from counts and centrality: neighbour diversity, the shuffle that keeps every
         pair, the groups on counts, centrality and joining
  Fig 5  regions and robustness: direction across cities, rules pooled by region, equal density,
         reliability, other definitions and sources
Supplementary figures
  S1  street segments: length and number of places
  S2  level-1 domains: who shares a street, who stands next door
  S3  like functions next door in detail: by region, by distance, over a few doors, themed streets
  S4  pairs of different categories: how many have a preference, the strongest in each direction
  S5  neighbour diversity and joining two functions, within cities
  S6  exact test at clear seams: groups for runs of at least 1 and 2 sites, categories against the main measure
  S7  co-location networks, raw and corrected
  S8  recurring patterns of length 3-10: power-law and exponential fits, against shuffled streets
  S9  street maps of like-with-like runs in five cities, observed and shuffled
  S10 streets with recurring sequences of 3, 6 and 10 sites in five cities

Everything is read from the aggregated outputs of s02-s23 and s26 under --base (default data/output/revision).
The panels on positional error, reliability, equal density, regional pooling and neighbour diversity read
the tables of the checks (step s21) from --checks (default <base>/checks).
Figs 1b, 2g, S9 and S10 also read the chains (<base>/chains/main/<city>) and the clipped road segments
(data/input/city_v2/<city>/<city>_segments_clipped.geoparquet); Fig 1b reads the Overture places of
its city as well.

Style: 180 mm wide, Arial 5-7 pt at final size, vector PDF with embedded fonts and 300 dpi PNG.
Palette: #ff8887, #ffd6d6, #f4f4f4, #c0e8f2, #81bbe0, with one darker shade of the red and of the blue
for thin lines and text, and a lilac and greys for further classes.

Usage  python code/s24_figures.py                      (all figures)
       python code/s24_figures.py --only 2 4 S1        (some of them)
Writes PDF and PNG files to <base>/figures/.
"""
import argparse
import glob
import json
import logging
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
logging.getLogger("matplotlib.axes._base").setLevel(logging.ERROR)

# ----------------------------------------------------------------------------- palette and chrome
RED, PINK, GREY, SKY, BLUE = "#ff8887", "#ffd6d6", "#f4f4f4", "#c0e8f2", "#81bbe0"   # the palette
RED_D, BLUE_D = "#e25c5c", "#4b8fc4"          # darker shades of the same hues: thin lines, text
LILAC, LILAC_D = "#cdb4e6", "#9b7cc4"         # further class
INK, INK2, MUTED = "#2f2f2f", "#5e5e5e", "#9a9a9a"
LINE, GRID, MID = "#c9c9c9", "#ececec", "#d9d9d9"
WHITE = "#ffffff"
DIVERGING = LinearSegmentedColormap.from_list("below_above", [RED_D, RED, PINK, GREY, SKY, BLUE, BLUE_D], N=256)
HALO = [pe.withStroke(linewidth=1.6, foreground=WHITE)]

MM = 1 / 25.4
W2 = 180 * MM                                  # double-column width

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 6, "axes.titlesize": 6.5, "axes.labelsize": 6,
    "xtick.labelsize": 5.5, "ytick.labelsize": 5.5, "legend.fontsize": 5.5,
    "axes.edgecolor": LINE, "axes.linewidth": 0.5, "axes.labelcolor": INK2, "axes.labelpad": 2.5,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.pad": 2, "ytick.major.pad": 2,
    "text.color": INK, "figure.facecolor": WHITE, "axes.facecolor": WHITE, "savefig.facecolor": WHITE,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "axes.unicode_minus": True,
    "lines.solid_capstyle": "round", "legend.frameon": False, "hatch.linewidth": 0.4,
})

# six broad functions (letters) and the groups of categories defined before ranking; same colours everywhere
LETTERS = "FSBPCO"
LETTER_TEXT = {"F": "food and drink", "S": "shopping", "B": "business services", "P": "personal services",
               "C": "civic", "O": "other"}
LETTER_FILL = {"F": RED, "S": PINK, "B": LILAC, "P": BLUE, "C": SKY, "O": "#e2e2e2"}
LETTER_EDGE = {"F": RED_D, "S": "#f0a3a3", "B": LILAC_D, "P": BLUE_D, "C": "#7fbfd4", "O": "#b5b5b5"}
GROUP_KEYS = ["personal services", "small public services", "everyday commerce", "original catalysts"]
GROUP_TEXT = {"personal services": "personal services", "small public services": "small public services",
              "everyday commerce": "everyday commerce", "original catalysts": "most central in raw networks"}
GROUP_COLOR = {"personal services": BLUE, "small public services": SKY, "everyday commerce": RED,
               "original catalysts": "#8c8c8c"}
GROUP_EDGE = {"personal services": BLUE_D, "small public services": "#6fb5cf", "everyday commerce": RED_D,
              "original catalysts": "#6a6a6a"}
LINK_GROUPS = {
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
GROUP_OF = {l: g for g, ls in LINK_GROUPS.items() for l in ls}

REGIONS = ["North America", "Europe", "East Asia", "South & SE Asia", "Latin America", "Africa"]
REGION_TEXT = {"South & SE Asia": "South and\nSouth-East Asia"}
REGION_SHORT = {"North America": "N America", "Europe": "Europe", "East Asia": "E Asia",
                "South & SE Asia": "S & SE Asia", "Latin America": "Latin America", "Africa": "Africa"}
REGION_OF = {
    "montreal": "North America", "new_york": "North America", "portland": "North America",
    "san_francisco": "North America", "toronto": "North America",
    "fukuoka": "East Asia", "kochi_japan": "East Asia", "kyoto": "East Asia", "seoul": "East Asia",
    "taipei": "East Asia", "tokyo": "East Asia",
    "bangkok": "South & SE Asia", "jakarta": "South & SE Asia", "manila": "South & SE Asia",
    "singapore": "South & SE Asia", "bangalore": "South & SE Asia", "mumbai": "South & SE Asia",
    "guadalajara": "Latin America", "mexico_city": "Latin America", "lima": "Latin America",
    "medellin": "Latin America", "sao_paulo": "Latin America",
}
AFRICA = {"cairo", "casablanca", "tunis", "lagos", "accra", "abidjan", "dakar", "nairobi",
          "addis_ababa", "dar_es_salaam", "kampala", "kigali", "kinshasa", "johannesburg", "cape_town"}
CITY_NAME = {"sao_paulo": "São Paulo", "medellin": "Medellín", "dar_es_salaam": "Dar es Salaam",
             "kochi_japan": "Kochi", "cambridge_uk": "Cambridge", "new_york": "New York"}
DOMAIN_NAME = {
    "food_and_drink": "food and drink", "shopping": "shopping",
    "services_and_business": "services and business", "lifestyle_services": "lifestyle services",
    "health_care": "health care", "education": "education",
    "community_and_government": "community and government", "cultural_and_historic": "cultural and historic",
    "arts_and_entertainment": "arts and entertainment", "sports_and_recreation": "sports and recreation",
    "lodging": "lodging", "travel_and_transportation": "travel and transport",
    "geographic_entities": "geographic features"}
DOMAIN_ORDER = ["food_and_drink", "shopping", "services_and_business", "lifestyle_services", "health_care",
                "education", "community_and_government", "cultural_and_historic", "arts_and_entertainment",
                "sports_and_recreation", "lodging", "travel_and_transportation", "geographic_entities"]
LABEL = {
    "sport_or_fitness_facility": "sport or fitness facility", "sport_or_recreation_club": "sport or recreation club",
    "outpatient_care_facility": "outpatient clinic", "specialized_medical_facility": "specialist clinic",
    "personal_or_beauty_service": "beauty and personal care", "wellness_service": "wellness service",
    "non_alcoholic_beverage_venue": "café or drinks venue", "alcoholic_beverage_venue": "bar",
    "ground_transport_facility_or_service": "ground transport",
    "food_and_beverage_store": "food store", "social_or_community_service": "social or community service",
    "religious_organization": "religious organisation", "place_of_worship": "place of worship",
    "place_of_learning": "school", "housing_or_property_service": "housing or property service",
    "real_estate_service": "real estate", "professional_service": "professional service",
    "financial_service": "financial service", "specialty_store": "specialty store",
    "vehicle_service": "vehicle repair", "vehicle_dealer": "vehicle dealer",
    "civic_organization": "civic organisation", "casual_eatery": "casual eatery",
    "educational_facility": "educational facility", "medical_service": "medical service",
    "performing_arts_venue": "performing arts venue", "movie_theater": "cinema", "gaming_venue": "gaming venue",
    "nightlife_venue": "nightlife venue", "laundry_service": "laundry", "technical_service": "repair and technical service",
    "arts_and_crafts_space": "arts and crafts space", "government_office": "government office",
    "public_utility": "public utility", "public_facility": "public facility", "historic_site": "historic site",
    "rental_service": "rental service", "convenience_store": "convenience store",
    "educational_service": "educational service", "sport_league": "sport league",
    "design_service": "design service", "media_service": "media service",
    "corporate_or_business_office": "corporate office", "fueling_station": "fuel station",
    "fashion_and_apparel_store": "fashion store", "public_safety_service": "public safety service",
    "animal_or_pet_service": "pet service", "event_or_party_service": "event service",
    "air_transport_facility_or_service": "air transport", "food_or_beverage_service": "catering service"}


L1_LETTER = {"food_and_drink": 0, "eat_and_drink": 0, "shopping": 1, "retail": 1,          # as in s12_beyond_pairs
             "services_and_business": 2, "professional_services": 2, "financial_service": 2,
             "real_estate": 2, "business_to_business": 2, "private_establishments_and_corporates": 2,
             "home_service": 2, "lifestyle_services": 3, "beauty_and_spa": 3, "pets": 3,
             "health_care": 4, "health_and_medical": 4, "education": 4, "community_and_government": 4,
             "public_service_and_government": 4, "cultural_and_historic": 4, "religious_organization": 4}
BUFFER_M = {"motorway": 200, "trunk": 150, "primary": 100, "secondary": 75, "tertiary": 50, "unclassified": 50,
            "residential": 25, "living_street": 15, "pedestrian": 15, "service": 30}           # as in r01
R_SITE = 3.0                                                # places within 3 m form one site
REGION_FILL = {"North America": BLUE, "Europe": LILAC, "East Asia": RED, "South & SE Asia": PINK,
               "Latin America": SKY, "Africa": "#9a9a9a"}
REGION_EDGE = {"North America": BLUE_D, "Europe": LILAC_D, "East Asia": RED_D, "South & SE Asia": "#f0a3a3",
               "Latin America": "#6fb5cf", "Africa": "#6a6a6a"}
# the street of Fig. 1b: a segment of Deptford High Street, London (Overture segment id)
STREET_1B = "427c1134-771e-4477-a05e-5632c60eddc4"

FEATURE_TEXT = {
    "like_street": "like functions share a street (N2 / N1)", "like_order": "like functions next door (O / N2)",
    "like_order_share": "like with like: share that lies in order", "info_order": "order share of neighbour information",
    "local_div": "local diversity below the shuffle (N2)", "food_apart": "food apart from business and civic (O / N2)",
    "themed_share": "streets with a theme", "theme_block": "theme in one block (O / N2)",
    "link_public": "small public services join two functions (O / N2)",
    "link_personal": "personal services join two functions (O / N2)",
    "link_commerce": "everyday commerce joins less often (O / N2)", "j2": "order beyond pairs, J2 (O / N3)",
    "interleave": "alternation exceeds hand-over (N3)", "inserts": "single inserts A-x-A (O / N3)",
    "long_blocks": "runs of at least 5 sites (O / N3)"}
FEATURE_SHORT = {
    "like_street": "share a street", "like_order": "next door", "like_order_share": "like with like in order",
    "info_order": "order share", "local_div": "local diversity", "food_apart": "food apart",
    "themed_share": "streets with a theme", "theme_block": "theme in one block", "link_public": "small public services",
    "link_personal": "personal services", "link_commerce": "everyday commerce", "j2": "beyond pairs, J2",
    "interleave": "alternation", "inserts": "single inserts", "long_blocks": "runs of ≥ 5 sites"}


def region(c):
    return "Africa" if c in AFRICA else REGION_OF.get(c, "Europe")


def cname(c):
    return CITY_NAME.get(c, c.replace("_", " ").title())


def lab(x, general="general"):
    """Readable level-2 label; labels that only repeat the level-1 domain are marked as general."""
    if x in DOMAIN_NAME:
        return f"{DOMAIN_NAME[x]} ({general})"
    return LABEL.get(x, str(x).replace("_", " "))


def read(base, rel, **kw):
    p = os.path.join(base, rel)
    if not os.path.exists(p):
        print("  missing", p)
        return None
    return pd.read_csv(p, **kw)


def per_city(base, pattern):
    fs = sorted(glob.glob(os.path.join(base, pattern)))
    if not fs:
        print("  missing", os.path.join(base, pattern))
        return None
    return pd.concat([pd.read_csv(f).assign(_city=os.path.basename(os.path.dirname(f))) for f in fs],
                     ignore_index=True)


def new_fig(height_mm, width_mm=180):
    return plt.figure(figsize=(width_mm * MM, height_mm * MM))


def style(ax, grid=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(True, axis=grid, color=GRID, linewidth=0.4)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", which="both", length=2)


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def panel(ax, letter, text="", dx=-24.0, dy=5.0):
    """Bold panel letter at the top-left corner of the panel (dx points left of the axes, over the
    axis label) and a short heading after it."""
    fig = ax.figure
    bb = ax.get_position()
    x = bb.x0 + dx / 72 / fig.get_figwidth()
    y = bb.y1 + dy / 72 / fig.get_figheight()
    fig.text(x, y, letter, fontsize=8, fontweight="bold", color=INK, ha="left", va="bottom")
    if text:
        fig.text(x + 9.5 / 72 / fig.get_figwidth(), y + 0.4 / 72 / fig.get_figheight(), text, fontsize=6.5,
                 color=INK, ha="left", va="bottom")


def panel_at(fig, x, y, letter, text=""):
    """Panel letter and heading at a figure position (fractions)."""
    fig.text(x, y, letter, fontsize=8, fontweight="bold", color=INK, ha="left", va="bottom")
    if text:
        fig.text(x + 9.5 / 72 / fig.get_figwidth(), y + 0.4 / 72 / fig.get_figheight(), text, fontsize=6.5,
                 color=INK, ha="left", va="bottom")


def pts_mm(mm):
    return mm * MM * 72


def shift(ax, left=0.0, right=0.0, bottom=0.0, top=0.0):
    """Move the edges of an axes (figure fractions; positive = inwards)."""
    b = ax.get_position()
    ax.set_position([b.x0 + left, b.y0 + bottom, b.width - left - right, b.height - bottom - top])


def tag(ax, x, y, text, color=INK, ha="center", va="center", fs=5.5, **kw):
    """Small value label on a white pad, so that it stays readable over points."""
    return ax.text(x, y, text, fontsize=fs, color=color, ha=ha, va=va, zorder=7,
                   bbox=dict(boxstyle="round,pad=0.12", facecolor=WHITE, edgecolor="none", alpha=0.9), **kw)


def refline(ax, x=None, y=None, color=MUTED, lw=0.8, z=1):
    """Reference line (no departure from the null model): heavier than the grid."""
    if x is not None:
        ax.axvline(x, color=color, linewidth=lw, zorder=z)
    if y is not None:
        ax.axhline(y, color=color, linewidth=lw, zorder=z)


def jitter(n, width, seed):
    return np.random.default_rng(seed).uniform(-width, width, n)


def city_dots(ax, x, y, s=7, color=SKY, edge=BLUE, z=2, alpha=1.0):
    ax.scatter(x, y, s=s, facecolor=color, edgecolor=edge, linewidth=0.35, zorder=z, alpha=alpha)


def by_region(ax, D, col, xlabel, seed=1, fmt="{:.2f}", ref=None, xlim=None, note_all=None, labels=True,
              median_color=RED_D):
    """One point per city, grouped by region, with the regional median as a bar (and written at the right)."""
    for i, g in enumerate(REGIONS):
        v = D.loc[D.group == g, col].dropna().values
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color=GREY, linewidth=0, zorder=0)
        city_dots(ax, v, i + jitter(len(v), 0.2, seed + i))
        m = np.median(v)
        ax.plot([m, m], [i - 0.36, i + 0.36], color=median_color, linewidth=1.4, zorder=4, solid_capstyle="butt")
        ax.text(1.0, i, fmt.format(m), transform=ax.get_yaxis_transform(), fontsize=5.5, color=INK, ha="right",
                va="center", zorder=5)
    if ref is not None:
        refline(ax, x=ref)
    ax.set_yticks(range(len(REGIONS)), [f"{REGION_TEXT.get(g, g)}" for g in REGIONS] if labels else [""] * 6)
    ax.set_ylim(len(REGIONS) - 0.5, -0.5)
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)
    style(ax, grid="x")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def small_text(fig, limit=5.0):
    """Visible text below the size limit (the journal asks for 5 pt or more)."""
    from matplotlib.text import Text
    return sorted({(round(t.get_fontsize(), 2), t.get_text()[:30]) for t in fig.findobj(Text)
                   if t.get_text().strip() and t.get_visible() and t.get_fontsize() < limit - 1e-6})


def save(fig, out, name, dpi=300, dpi_pdf=None):
    os.makedirs(out, exist_ok=True)
    for size, text in small_text(fig):
        print(f"  WARNING text below 5 pt ({size}): {text!r}")
    fig.savefig(os.path.join(out, name + ".pdf"), **({"dpi": dpi_pdf} if dpi_pdf else {}))
    fig.savefig(os.path.join(out, name + ".png"), dpi=dpi)
    plt.close(fig)
    print("  wrote", os.path.join(out, name + ".pdf / .png"))


def log2ticks(ax, axis, vals, fmt="{:g}"):
    t = [fmt.format(v) for v in vals]
    (ax.set_xticks if axis == "x" else ax.set_yticks)(np.log2(vals), t)


# ============================================================================= maps (Figs 2g, S9)
def map_inputs(base, input_dir, city, places=False):
    """True when the chains and street segments (and places) of a city are available for the map panels."""
    need = [os.path.join(base, "chains", "main", city, f"{city}_pois.parquet"),
            os.path.join(input_dir, city, f"{city}_segments_clipped.geoparquet")]
    if places:
        need.append(os.path.join(input_dir, city, f"{city}_place.geoparquet"))
    missing = [p for p in need if not os.path.exists(p)]
    if missing:
        print(f"  map panel of {city} left out; missing: " + ", ".join(missing))
    return not missing


MAP_NOTE = ("This panel is drawn from the chains and street segments of {city},\n"
            "which are not part of the shipped results (see README, full data).")


def city_layers(base, input_dir, city, R=3.0, kmin=3, seed=12345, window=None, margin=400.0, repeats=None):
    """Street segments of a city (projected, clipped to the window) with, for the observed sequence and one
    shuffle within streets (N2) and across the city (N1), the stretch of every street that holds a run of at
    least kmin sites with the same level-2 category. window: (x0, y0, x1, y1) in the city's UTM zone."""
    import zlib

    import geopandas as gpd
    import shapely
    import seqlib as sq
    from s19_street_maps import first_existing, read_geo, run_stretches, zoom_window
    segs = read_geo(first_existing(os.path.join(input_dir, city, f"{city}_segments_clipped.geoparquet"),
                                   os.path.join(input_dir, city, f"{city}_segments_slim.parquet")))
    if segs.crs is None:
        segs = segs.set_crs(4326)
    segs = segs.to_crs(4326)
    utm = segs.estimate_utm_crs()
    if window is not None:
        import pyproj
        tr = pyproj.Transformer.from_crs(utm, 4326, always_xy=True)
        xs, ys = tr.transform([window[0] - margin, window[2] + margin, window[0] - margin, window[2] + margin],
                              [window[1] - margin, window[1] - margin, window[3] + margin, window[3] + margin])
        segs = segs.cx[min(xs):max(xs), min(ys):max(ys)]
    segs = segs.to_crs(utm)[["id", "class", "geometry"]].reset_index(drop=True)
    po = sq.load_pois(os.path.join(base, "chains", "main"), city)
    _, sites = sq.make_sites(po, R)
    n_st = int(po.cid.max()) + 1
    first = po.drop_duplicates("cid")
    street_ids = first.street_id.values
    slen = first.street_length_m.values.astype(float)
    cid = sites.cid.values.astype(np.int64)
    codes = pd.factorize(sites.l2.values)[0].astype(np.int64)
    n_sites = np.bincount(cid, minlength=n_st)
    xs_ = sites.x.values
    rng = np.random.default_rng([seed, zlib.crc32(city.encode())])
    worlds = {"observed": codes, "N2": sq.shuffle_street(codes, cid, rng), "N1": sq.shuffle_city(codes, rng)}
    out = {"segs": segs, "utm": utm, "n_sites": pd.Series(n_sites, index=street_ids)}
    if repeats:                                              # streets holding a sequence that recurs elsewhere (as r10)
        from s20_repeat_maps import repeated_windows
        out["repeat"] = {L: set(street_ids[np.unique(repeated_windows(codes, cid, L)[1])]) for L in repeats}
    for name, c in worlds.items():
        new = np.r_[True, (cid[1:] != cid[:-1]) | (c[1:] != c[:-1])]
        run_id = np.cumsum(new) - 1
        runs = pd.DataFrame({"cid": cid[new], "len": np.bincount(run_id), "start": np.flatnonzero(new)})
        best = runs[runs.len >= kmin].sort_values(["cid", "len"], ascending=[True, False],
                                                  kind="mergesort").drop_duplicates("cid")
        k = best.cid.values
        with np.errstate(divide="ignore", invalid="ignore"):
            p0 = np.clip(xs_[best.start.values] / slen[k], 0, 1)
            p1 = np.clip(xs_[best.start.values + best.len.values - 1] / slen[k], 0, 1)
        rs = segs[["id", "geometry"]].merge(pd.DataFrame({"id": street_ids[k], "p0": p0, "p1": p1}), on="id")
        rs = rs[rs.geometry.notna() & ~rs.geometry.is_empty & np.isfinite(rs.p0) & np.isfinite(rs.p1)]
        geoms = rs.geometry.values
        part = run_stretches(geoms, rs.p0.values, rs.p1.values, 25.0) if len(rs) else geoms
        drawn = np.where(shapely.length(geoms) <= 300.0, geoms, part) if len(rs) else geoms
        out[name] = gpd.GeoDataFrame(geometry=list(drawn), crs=segs.crs)
        elig = n_sites >= 3
        has = np.zeros(n_st, bool)
        has[k] = True
        out[name + "_share"] = float(has[elig].mean())
    return out


def draw_run_map(ax, layers, world, win, lw=(0.25, 0.55, 1.3), scalebar=500, raster=False, hi=None, ge=3):
    """Streets in the window: all, those with at least ge sites, and the highlighted ones (the runs of a
    world, or the lines given in hi)."""
    segs = layers["segs"]
    ns = segs.id.map(layers["n_sites"]).fillna(0).values
    sub = segs.cx[win[0]:win[2], win[1]:win[3]]
    nsub = ns[sub.index.values]
    kw = {"rasterized": True} if raster else {}
    sub[nsub < ge].plot(ax=ax, color="#e9e9e9", linewidth=lw[0], zorder=1, **kw)
    if (nsub >= ge).any():
        sub[nsub >= ge].plot(ax=ax, color="#bdbdbd", linewidth=lw[1], zorder=2, **kw)
    st = (layers[world] if hi is None else hi).cx[win[0]:win[2], win[1]:win[3]]
    if len(st):
        st.plot(ax=ax, color=BLUE_D, linewidth=lw[2], zorder=3, capstyle="round", **kw)
    ax.set_xlim(win[0], win[2])
    ax.set_ylim(win[1], win[3])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(LINE)
        s.set_linewidth(0.5)
    if scalebar:
        xb = win[2] - 0.06 * (win[2] - win[0]) - scalebar
        yb = win[1] + 0.05 * (win[3] - win[1])
        ax.plot([xb, xb + scalebar], [yb, yb], color=INK, linewidth=1.2, solid_capstyle="butt", zorder=6,
                path_effects=[pe.withStroke(linewidth=2.6, foreground=WHITE)])
        ax.text(xb + scalebar / 2, yb + 0.02 * (win[3] - win[1]), f"{scalebar:g} m" if scalebar < 1000 else
                f"{scalebar / 1000:g} km", ha="center", va="bottom", fontsize=5.5, color=INK, zorder=6,
                path_effects=HALO)


# ============================================================================= Fig 3
def matrix6(ax, A, text, bold, vmax, cbar_label, ylabels=True, lower=True, cbar=True, fs=5.2, diag_dash=False,
            cbar_pos=(0.44, 0.83, 0.52, 0.045)):
    """Letter x letter matrix of ratios (colour: log2), numbers in the cells, bold where the rule holds."""
    n = len(LETTERS)
    mesh = ax.pcolormesh(np.ma.masked_invalid(A), cmap=DIVERGING, vmin=-vmax, vmax=vmax, edgecolors=WHITE,
                         linewidth=1.0)
    for (i, j), t in text.items():
        strong = abs(A[i, j]) >= 0.78 * vmax
        ax.text(j + 0.5, i + 0.5, t, ha="center", va="center", fontsize=fs,
                color=WHITE if strong else (INK if bold.get((i, j)) else INK2),
                fontweight="bold" if bold.get((i, j)) else "normal")
    if diag_dash:
        for i in range(n):
            ax.text(i + 0.5, i + 0.5, "–", ha="center", va="center", fontsize=6, color=MUTED)
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    ax.set_aspect("equal")
    ax.set_anchor("NW")
    ax.set_xticks(np.arange(n) + 0.5, list(LETTERS), fontsize=6)
    ax.set_yticks(np.arange(n) + 0.5, [f"{LETTER_TEXT[c]}  {c}" for c in LETTERS] if ylabels else list(LETTERS),
                  fontsize=5.5 if ylabels else 6)
    ax.tick_params(length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    if cbar:
        cax = ax.inset_axes(list(cbar_pos))
        cb = plt.colorbar(mesh, cax=cax, orientation="horizontal", ticks=[-vmax, 0, vmax])
        cb.outline.set_visible(False)
        cb.ax.set_xticklabels([f"{2 ** -vmax:.2f}", "1", f"{2 ** vmax:.2f}"])
        cb.ax.tick_params(labelsize=5, length=0, colors=INK2, pad=1.5)
        cax.set_title(cbar_label, fontsize=5.2, color=INK2, loc="left", pad=2)
    return mesh


def city_tails(R, lengths):
    """Per city: runs of at least L sites, all letters or labels pooled, observed / N3."""
    rows = []
    for L in lengths:
        d = R[R.length >= L].groupby("_city")[["obs", "N3"]].sum()
        d = d[d.N3 >= 5]
        rows.append(pd.DataFrame({"city": d.index, "L": L, "r": (d.obs / d.N3).values}))
    return pd.concat(rows, ignore_index=True)


def noise_table(A, min_alt=30):
    rows = []
    for gap in sorted(A.min_gap.unique()):
        o = A[(A.world == "observed") & (A.min_gap == gap) & (A.n_alt >= min_alt)]
        r = {"gap": gap, "cities": o.city.nunique(), "obs": o.IX.median(), "above": int((o.IX > 1).sum()),
             "values": o.IX.values}
        for sd in sorted(A[A.world != "observed"].noise_sd.unique()):
            v = A[(A.world != "observed") & (A.min_gap == gap) & (A.noise_sd == sd) &
                  A.city.isin(o.city)].groupby("city").IX.mean()
            r[f"noise{sd:g}"] = v.median()
        rows.append(r)
    return rows


# ============================================================================= panels (shared by main and SI figures)
def gcol(label):
    """Fill and edge colour of a category: that of its predefined group, grey otherwise."""
    g = GROUP_OF.get(label)
    return (GROUP_COLOR[g], GROUP_EDGE[g]) if g else ("#dedede", "#b9b9b9")


def sign_p(k, n):
    """Exact two-sided sign test: k of n cities on one side."""
    from math import comb
    if n <= 0:
        return 1.0
    k = max(k, n - k)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def group_handles(other=True):
    hs = [Line2D([], [], marker="o", linestyle="", markerfacecolor=GROUP_COLOR[g], markeredgecolor=GROUP_EDGE[g],
                 markeredgewidth=0.4, markersize=3.6, label=GROUP_TEXT[g]) for g in GROUP_KEYS]
    if other:
        hs.append(Line2D([], [], marker="o", linestyle="", markerfacecolor="#dedede", markeredgecolor="#b9b9b9",
                         markeredgewidth=0.4, markersize=3.6, label="other categories"))
    return hs


def p_two_layers(ax, G):
    """Like with like in two layers: sharing a street (E2 / E1) and standing next door (O / E2)."""
    x, y = np.log2(G.med_str), np.log2(G.med_ord)
    xmax = 4.6
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.035, 0.72)
    for s, xe, text in ((0.1, 4.57, "order = 10%"), (0.2, 2.8, "order = 20% of the clustering")):
        k = s / (1 - s)
        ax.plot([0, xmax], [0, xmax * k], color=LINE, linewidth=0.7, zorder=1)
        p0, p1 = ax.transData.transform([(0, 0), (1, k)])
        ang = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
        ax.text(xe, xe * k + 0.012, text, fontsize=5, color=MUTED, ha="right", va="bottom",
                rotation=ang, rotation_mode="anchor")
    tog = (G.order_rule == "together").values
    ax.scatter(x[~tog], y[~tog], s=13, facecolor=WHITE, edgecolor=MUTED, linewidth=0.6, zorder=3,
               label=f"not a rule ({(~tog).sum()})")
    ax.scatter(x[tog], y[tog], s=13, facecolor=BLUE, edgecolor=BLUE_D, linewidth=0.45, zorder=3,
               label=f"next door: rule ({tog.sum()} categories)")
    show = {"fueling_station": (-5, 0, "right"), "legal_service": (5, 0, "left"), "government_office": (5, 2, "left"),
            "hotel": (5, -1, "left"), "restaurant": (-6, -15, "center"), "animal_or_pet_service": (-5, 1, "right"),
            "fashion_and_apparel_store": (5, -1, "left"), "vehicle_dealer": (-5, -3, "right"),
            "personal_or_beauty_service": (-14, 20, "center")}
    for _, r in G[G.label.isin(show)].iterrows():
        dx, dy, ha = show[r.label]
        far = abs(dy) > 8
        ax.annotate(lab(r.label), (np.log2(r.med_str), np.log2(r.med_ord)), xytext=(dx, dy),
                    textcoords="offset points", fontsize=5, color=INK2, ha=ha, va="center", path_effects=HALO,
                    zorder=4, arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.4, shrinkA=3, shrinkB=2.2)
                    if far else None)
    refline(ax, y=0)
    log2ticks(ax, "y", [1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6], "{:.1f}")
    log2ticks(ax, "x", [1, 1.5, 2, 3, 5, 8, 12, 20])
    ax.set_xlabel("Sharing a street, E2 / E1 (log scale)")
    ax.set_ylabel("Standing next door, O / E2 (log scale)")
    style(ax, grid="both")
    share = np.log2(G.med_ord.median()) / (np.log2(G.med_ord.median()) + np.log2(G.med_str.median()))
    ax.legend(loc="upper left", handletextpad=0.2, borderaxespad=0.3, labelspacing=0.3, markerscale=1.0)
    ax.text(0.985, 0.075, f"median category: ×{G.med_str.median():.2f} by sharing a street,\n"
            f"a further ×{G.med_ord.median():.2f} next door ({share:.0%} of the clustering)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=5.5, color=INK, path_effects=HALO,
            linespacing=1.25)
    return share


def p_gap_decay(ax, ok):
    """Neighbouring places of the same category, by the distance between them."""
    cols = ["gap_ratio_0_0.5", "gap_ratio_0.5_3", "gap_ratio_3_10", "gap_ratio_10_30", "gap_ratio_30_inf"]
    xl = ["< 0.5", "0.5–3", "3–10", "10–30", "≥ 30"]
    V = ok[cols].values
    for row in V:
        ax.plot(range(len(cols)), row, color=SKY, linewidth=0.45, zorder=2, alpha=0.9)
    med = np.nanmedian(V, axis=0)
    ax.plot(range(len(cols)), med, color=BLUE_D, linewidth=1.3, zorder=4)
    ax.scatter(range(len(cols)), med, s=16, facecolor=BLUE_D, edgecolor=WHITE, linewidth=0.6, zorder=5)
    for i, m in enumerate(med):
        tag(ax, i + 0.09, m + 0.075, f"{m:.2f}", ha="left")
    refline(ax, y=1)
    ax.set_xticks(range(len(cols)), xl)
    ax.set_xlim(-0.3, len(cols) - 0.55)
    ax.set_ylim(0.7, 2.25)
    ax.set_xlabel("Distance between neighbouring places (m)")
    ax.set_ylabel("Same category as neighbour, O / E2")
    style(ax, grid="y")
    ax.legend(handles=[Line2D([], [], color=BLUE_D, linewidth=1.3, marker="o", markersize=3, markeredgecolor=WHITE,
                              markeredgewidth=0.5, label=f"median of {len(ok)} cities"),
                       Line2D([], [], color=SKY, linewidth=0.8, label="single cities")],
              loc="upper right", borderaxespad=0.3, handlelength=1.6, labelspacing=0.3)


def p_local_diversity(ax, L):
    """Local diversity against the street shuffled (order) and the city shuffled (total)."""
    d = L[(L.level == "l2") & (L["sample"] == "common")].copy()
    d["vsN2"] = d.D_obs / d.D_N2
    d["vsN1"] = d.D_obs / d.D_N1
    rs = sorted(d.r.unique())
    for key, col_l, col_d, off, name in (("vsN1", PINK, RED_D, 0.14, "relative to N1 (total)"),
                                         ("vsN2", SKY, BLUE_D, -0.14, "relative to N2 (order)")):
        meds = []
        for i, r_ in enumerate(rs):
            v = d[d.r == r_][key].values
            ax.scatter(i + off + jitter(len(v), 0.09, 20 + i), v, s=5, facecolor=col_l, edgecolor="none", zorder=2)
            meds.append(np.median(v))
        ax.plot(np.arange(len(rs)) + off, meds, color=col_d, linewidth=1.3, zorder=4, label=name)
        ax.scatter(np.arange(len(rs)) + off, meds, s=16, facecolor=col_d, edgecolor=WHITE, linewidth=0.6, zorder=5)
        for i, mm_ in enumerate(meds):
            if i in (0, 2, 4):
                tag(ax, i + off + (0.2 if key == "vsN2" else -0.2), mm_, f"{mm_:.3f}",
                    ha="left" if key == "vsN2" else "right")
    refline(ax, y=1)
    ax.set_xticks(range(len(rs)), [f"{r_:g}" for r_ in rs])
    ax.set_xlim(-0.5, len(rs) - 0.5)
    ax.set_ylim(0.80, 1.085)
    ax.set_yticks([0.80, 0.85, 0.90, 0.95, 1.00])
    ax.set_xlabel("Window: number of consecutive sites, r")
    ax.set_ylabel("Local diversity, observed / expected")
    style(ax, grid="y")
    h, l_ = ax.get_legend_handles_labels()
    ax.legend(handles=h[::-1] + [Line2D([], [], color=MUTED, linewidth=0.8)],
              labels=l_[::-1] + ["entropy of the whole street (unchanged by N2)"],
              loc="upper left", borderaxespad=0.3, handlelength=1.6, labelspacing=0.25, ncol=1)


def p_long_runs(ax, RL, R2):
    """Runs of at least k like sites against N3, per city: six letters and level-2 categories."""
    lengths = [2, 3, 4, 5, 6]
    tl = city_tails(RL, lengths)
    t2 = city_tails(R2, lengths[:-1])
    counts = []
    for k, L in enumerate(lengths):
        v = tl[tl.L == L].r.values
        city_dots(ax, k - 0.13 + jitter(len(v), 0.09, 30 + k), np.clip(v, 0.845, 1.255), s=5, edge="none")
        counts.append(f"{(v > 1 + 1e-9).sum()}/{len(v)}")
        v2 = t2[t2.L == L].r.values
        if len(v2):
            ax.scatter(k + 0.13 + jitter(len(v2), 0.09, 40 + k), np.clip(v2, 0.845, 1.255), s=5, facecolor="#e7dcf3",
                       edgecolor="none", zorder=2)
    ml = tl.groupby("L").r.median().reindex(lengths)
    m2 = t2.groupby("L").r.median().reindex(lengths[:-1])
    ax.plot(np.arange(len(lengths)) - 0.13, ml.values, color=BLUE_D, linewidth=1.3, zorder=4, label="six letters")
    ax.scatter(np.arange(len(lengths)) - 0.13, ml.values, s=15, facecolor=BLUE_D, edgecolor=WHITE, linewidth=0.6,
               zorder=5)
    ax.plot(np.arange(len(lengths) - 1) + 0.13, m2.values, color=LILAC_D, linewidth=1.3, zorder=4,
            label="level-2 categories")
    ax.scatter(np.arange(len(lengths) - 1) + 0.13, m2.values, s=15, facecolor=LILAC_D, edgecolor=WHITE,
               linewidth=0.6, zorder=5)
    refline(ax, y=1)
    ax.set_xticks(range(len(lengths)), [f"≥ {L}\n{c}" for L, c in zip(lengths, counts)])
    ax.set_xlim(-0.5, len(lengths) - 0.5)
    ax.set_ylim(0.84, 1.26)
    ax.set_yticks([0.9, 1.0, 1.1, 1.2])
    ax.set_xlabel("Run of at least k like sites\n(below: cities above N3)")
    ax.set_ylabel("Runs, observed / N3")
    style(ax, grid="y")
    ax.legend(loc="upper left", borderaxespad=0.2, handlelength=1.5, labelspacing=0.25)


def p_next_door_matrix(ax, T, cbar_pos=(0.47, 0.80, 0.50, 0.05)):
    """Six letters: who stands next door (O / E2, median city); bold where the rule holds."""
    n = len(LETTERS)
    Amat = np.full((n, n), np.nan)
    txt, bold = {}, {}
    for _, r in T.iterrows():
        i, j = sorted((LETTERS.index(r.a), LETTERS.index(r.b)), reverse=True)
        Amat[i, j] = np.log2(r.med_ord)
        txt[i, j] = f"{r.med_ord:.2f}"
        bold[i, j] = r.order_rule in ("together", "apart")
    matrix6(ax, Amat, txt, bold, 0.25, "next door, O / E2\n(median city)", cbar_pos=cbar_pos)


def pair_classes(P):
    wm = P[P.well_measured & ~P.self]
    cnt = wm.order_rule.value_counts()
    free = int(cnt.get("free", 0))
    weak = int(cnt.get("weakly together", 0)) + int(cnt.get("weakly apart", 0))
    return wm, cnt, free, weak


def p_pair_bar(axb, P, legend_anchor=(-0.005, -0.3), fs=5.2):
    """The pairs of different categories by rule, as one stacked bar."""
    wm, cnt, free, weak = pair_classes(P)
    cls = [("together", BLUE), ("weakly together", SKY), ("free", "#e4e4e4"), ("weakly apart", PINK), ("apart", RED)]
    left = 0
    for key, col in cls:
        k = int(cnt.get(key, 0))
        axb.barh(0, k, left=left, color=col, edgecolor=WHITE, linewidth=0.5, height=1)
        left += k
    axb.set_xlim(0, len(wm))
    axb.set_ylim(-0.5, 0.5)
    bare(axb)
    axb.set_title(f"{len(wm)} pairs of different categories: {(free + weak) / len(wm):.0%} have no strong preference",
                  fontsize=5.5, color=INK, loc="left", pad=2.5)
    axb.legend(handles=[Patch(facecolor=BLUE, edgecolor="none", label=f"together {cnt.get('together', 0)}"),
                        Patch(facecolor=SKY, edgecolor="none", label=f"weak {weak}"),
                        Patch(facecolor="#e4e4e4", edgecolor="none", label=f"none {free}"),
                        Patch(facecolor=RED, edgecolor="none", label=f"apart {cnt.get('apart', 0)}")],
               loc="upper left", bbox_to_anchor=legend_anchor, ncol=4, handlelength=0.8, handleheight=0.7,
               columnspacing=1.0, handletextpad=0.35, fontsize=fs, borderaxespad=0)


def p_meet_pairs(ax, M):
    """The 15 pairs of letters: alternation and hand-over against N3."""
    Ms = M.sort_values("median_interleave_log2", ascending=True).reset_index(drop=True)
    for i, r in Ms.iterrows():
        ax.plot([r.switch_vs_N3, r.alternate_vs_N3], [i, i], color=MID, linewidth=0.8, zorder=1)
        ax.scatter([r.alternate_vs_N3], [i], s=11, facecolor=BLUE, edgecolor=BLUE_D, linewidth=0.4, zorder=3)
        ax.scatter([r.switch_vs_N3], [i], s=11, facecolor=RED, edgecolor=RED_D, linewidth=0.4, zorder=3)
        sig = r.p < 0.01
        ax.text(1.0, i, f"{r.interleave_above}/{r.interleave_above + r.interleave_below}", fontsize=5,
                transform=ax.get_yaxis_transform(), color=INK if sig else MUTED, ha="right", va="center",
                fontweight="bold" if sig else "normal")
    ax.text(1.0, len(Ms) - 0.25, "cities", transform=ax.get_yaxis_transform(), fontsize=5, color=MUTED, ha="right",
            va="bottom")
    refline(ax, x=1)
    ax.set_yticks(range(len(Ms)), [f"{r.a} · {r.b}" for _, r in Ms.iterrows()], fontsize=5.3)
    ax.set_ylim(-0.7, len(Ms) + 0.6)
    ax.set_xlim(0.9, 1.175)
    ax.set_xticks([0.9, 1.0, 1.1])
    ax.set_xlabel("Observed / N3\n(bold: cities, P < 0.01)")
    style(ax, grid="x")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[Line2D([], [], marker="o", linestyle="", markerfacecolor=BLUE, markeredgecolor=BLUE_D,
                              markeredgewidth=0.4, markersize=3.6, label="alternation A-B-A-B"),
                       Line2D([], [], marker="o", linestyle="", markerfacecolor=RED, markeredgecolor=RED_D,
                              markeredgewidth=0.4, markersize=3.6, label="hand-over A-A-B-B")],
              loc="lower left", bbox_to_anchor=(-0.3, 1.0), ncol=1, handletextpad=0.1, labelspacing=0.2,
              borderaxespad=0.1)
    return int((M.interleave_above > M.interleave_below).sum()), len(M)


def p_meet_noise(ax, A):
    """Alternation over hand-over by the minimum gap between sites, against positional error alone."""
    NT = noise_table(A)
    xs = np.arange(len(NT))
    for i, r in enumerate(NT):
        city_dots(ax, i + jitter(len(r["values"]), 0.14, 60 + i), np.clip(r["values"], 0.77, 1.5), s=5, edge="none")
    ax.plot(xs, [r["obs"] for r in NT], color=BLUE_D, linewidth=1.3, zorder=4, label="observed")
    ax.scatter(xs, [r["obs"] for r in NT], s=15, facecolor=BLUE_D, edgecolor=WHITE, linewidth=0.6, zorder=5)
    for sd, ls in ((5, (0, (4, 1.5))), (10, (0, (1, 1.2)))):
        ax.plot(xs, [r[f"noise{sd:g}"] for r in NT], color=INK2, linewidth=0.9, linestyle=ls, zorder=3,
                label=f"positional error of {sd} m only")
    for i, r in enumerate(NT):
        tag(ax, i + 0.12, r["obs"] + 0.045, f"{r['obs']:.2f}", ha="left")
    refline(ax, y=1)
    ax.set_xticks(xs, [("all" if r["gap"] == 0 else f"≥ {r['gap']:g} m") + f"\n{r['above']}/{r['cities']}" for r in NT])
    ax.set_xlim(-0.45, len(NT) - 0.4)
    ax.set_ylim(0.75, 1.72)
    ax.set_yticks([0.8, 1.0, 1.2, 1.4, 1.6])
    ax.set_xlabel("Minimum gap between sites\n(below: cities above 1)")
    ax.set_ylabel("Alternation / hand-over")
    style(ax, grid="y")
    ax.legend(loc="upper left", borderaxespad=0.1, handlelength=1.7, labelspacing=0.2, fontsize=5.2)


def p_insert_matrix(ax, I):
    """Single inserts A-x-A against N3 by host and insert (six letters)."""
    n = len(LETTERS)
    Imat = np.full((n, n), np.nan)
    txt, bold = {}, {}
    for _, r in I.iterrows():
        i, j = LETTERS.index(r.host), LETTERS.index(r.insert)
        Imat[i, j] = np.log2(r.vs_N3)
        txt[i, j] = f"{r.vs_N3:.2f}"
        bold[i, j] = r.p < 0.01
    matrix6(ax, Imat, txt, bold, 0.065, "", ylabels=False, cbar=False, diag_dash=True, fs=5.0)
    above = int((I.vs_N3 > 1).sum())
    ax.set_xlabel(f"Insert x in A-x-A,\nobserved / N3 ({above} of {len(I)}\nabove 1; bold: P < 0.01)")
    ax.set_ylabel("Host A", labelpad=1)


def p_group_strip(ax, values, fmt, C1, C2, lo, hi, seed=70, labels=True, summary=None):
    """One row per predefined group: a point per city, the median (or the value given in summary) as a bar,
    and two columns of numbers at the right. values: {group: array of city values}."""
    tr = ax.get_yaxis_transform()
    for i, g in enumerate(GROUP_KEYS):
        v = np.asarray(values[g], float)
        v = v[np.isfinite(v)]
        ax.scatter(np.clip(v, lo + 0.005, hi - 0.005), i + jitter(len(v), 0.22, seed + i), s=3.5,
                   facecolor=GROUP_COLOR[g], edgecolor="none", alpha=0.45, zorder=2)
        m = np.median(v) if summary is None else summary[g]
        ax.plot([m, m], [i - 0.4, i + 0.4], color=GROUP_EDGE[g], linewidth=1.5, zorder=4, solid_capstyle="butt")
        ax.text(C1, i, fmt(m), transform=tr, fontsize=5.5, color=INK, ha="left", va="center")
        ax.text(C2, i, f"{int((v > 1).sum())}/{len(v)}", transform=tr, fontsize=5.5, color=INK2, ha="right",
                va="center")
        if labels:
            ax.text(-0.14, i, GROUP_TEXT[g], transform=tr, fontsize=5.5, color=INK, ha="right", va="center")
            ax.scatter([-0.07], [i], s=10, marker="o", facecolor=GROUP_COLOR[g], edgecolor=GROUP_EDGE[g],
                       linewidth=0.4, transform=tr, clip_on=False, zorder=5)
    ax.text(C2, -1.0, "cities > 1", transform=tr, fontsize=5, color=MUTED, ha="right", va="center")
    refline(ax, x=1)
    ax.set_xlim(lo, hi)
    ax.set_ylim(len(GROUP_KEYS) - 0.45, -0.55)
    ax.set_yticks([])
    style(ax, grid="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", length=2)


def p_flanks(ax, F, wide=1.40, left=-1.32):
    """Non-commercial categories beside a run of at least three shopping or food sites."""
    Fk = F[F.n >= 16].sort_values("pooled_ratio", ascending=False).reset_index(drop=True)
    Fk = Fk[~Fk.l2.isin(DOMAIN_NAME)].reset_index(drop=True)
    nf = len(Fk)
    tr = ax.get_yaxis_transform()
    for i, r in Fk.iterrows():
        c, ce = gcol(r.l2)
        solid = r.n >= 20
        if i % 2 == 0:
            ax.add_patch(Rectangle((left, i - 0.5), -left + wide, 1.0, transform=tr, facecolor=GREY, edgecolor="none",
                                   clip_on=False, zorder=0))
        ax.plot([1, r.pooled_ratio], [i, i], color=ce if GROUP_OF.get(r.l2) else MID, linewidth=0.9, zorder=2,
                solid_capstyle="butt")
        ax.scatter([r.pooled_ratio], [i], s=9, facecolor=c if solid else WHITE, edgecolor=ce, linewidth=0.5, zorder=3)
        ax.text(-0.06, i, lab(r.l2), transform=tr, fontsize=5, color=INK, ha="right", va="center")
        ax.text(wide - 0.04, i, f"{r.pooled_ratio:.2f}", transform=tr, fontsize=5, color=INK, ha="right", va="center")
    refline(ax, x=1)
    ax.set_xlim(0.9, 1.115)
    ax.set_ylim(nf - 0.5, -0.5)
    ax.set_yticks([])
    ax.set_xticks([0.9, 1.0, 1.1])
    style(ax, grid="x")
    ax.spines["left"].set_visible(False)
    return nf


def flank_rows(F):
    Fk = F[F.n >= 16]
    return int((~Fk.l2.isin(DOMAIN_NAME)).sum())


def p_junctions(ax, TY, head_x, K1=1.42, K2=1.93):
    """Sites within 15 m of a junction and first or last sites, by group and type of street, against N2."""
    TY = TY.copy()
    TY["group"] = TY.lab.map(GROUP_OF)
    TY = TY.dropna(subset=["group"])
    groups = ["everyday commerce", "personal services", "small public services"]
    stypes = [("mixed", "Mixed streets"), ("commercial", "Commercial streets"),
              ("services_and_business", "Business-service streets")]
    tr = ax.get_yaxis_transform()
    y, heads = 0.0, []
    for st, name in stypes:
        heads.append((y, name))
        y += 1.0
        for g in groups:
            d = TY[(TY.stype == st) & (TY.group == g)].groupby("_city")[["corner", "corner_E", "gate", "gate_E"]].sum()
            for sig, off, mk, fc, ec, kx in (("corner", -0.16, "o", BLUE, BLUE_D, K1), ("gate", 0.16, "D", WHITE, LILAC_D, K2)):
                e = d[d[f"{sig}_E"] >= 5]
                r = e[sig] / e[f"{sig}_E"]
                if not len(r):
                    continue
                m = r.median()
                q1, q3 = r.quantile([0.25, 0.75])
                ax.plot([max(q1, 0.71), min(q3, 1.44)], [y + off] * 2, color=ec, linewidth=0.8, zorder=2,
                        solid_capstyle="butt")
                ax.scatter([m], [y + off], s=13 if mk == "o" else 10, marker=mk, facecolor=fc, edgecolor=ec,
                           linewidth=0.6, zorder=3)
                ax.text(kx, y, f"{(r > 1).sum()}/{len(r)}", transform=tr, fontsize=5, color=INK2, ha="right",
                        va="center")
            ax.text(-0.06, y, g, transform=tr, fontsize=5.5, color=INK, ha="right", va="center")
            ax.scatter([-0.06 - 0.0], [y], s=0)
            y += 1.0
        y += 0.35
    for yi, name in heads:
        ax.text(head_x, yi, name, transform=tr, fontsize=5.5, color=INK, ha="left", va="center", fontweight="bold")
    ax.scatter([K1 - 0.17], [0], s=13, marker="o", facecolor=BLUE, edgecolor=BLUE_D, linewidth=0.6, transform=tr,
               clip_on=False)
    ax.scatter([K2 - 0.17], [0], s=10, marker="D", facecolor=WHITE, edgecolor=LILAC_D, linewidth=0.6, transform=tr,
               clip_on=False)
    ax.text(K2, -1.0, "cities > 1", transform=tr, fontsize=5, color=MUTED, ha="right", va="center")
    refline(ax, x=1)
    ax.set_xlim(0.7, 1.45)
    ax.set_ylim(y - 0.6, -0.55)
    ax.set_yticks([])
    ax.set_xticks([0.8, 1.0, 1.2, 1.4])
    ax.set_xlabel("Observed / N2\n(median city; line: interquartile range)")
    style(ax, grid="x")
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[Line2D([], [], marker="o", linestyle="", markerfacecolor=BLUE, markeredgecolor=BLUE_D,
                              markeredgewidth=0.6, markersize=3.6, label="within 15 m of a junction"),
                       Line2D([], [], marker="D", linestyle="", markerfacecolor=WHITE, markeredgecolor=LILAC_D,
                              markeredgewidth=0.6, markersize=3.2, label="first or last site")],
              loc="lower left", bbox_to_anchor=(head_x - 0.03, 1.07), ncol=2, handletextpad=0.1,
              columnspacing=0.8, borderaxespad=0.1)


def join_ranking(Lb):
    """Categories in at least 20 cities: joining two functions against N2, with the sign test across cities."""
    j = Lb[(Lb.measure == "joins") & (Lb.null == "N2") & (Lb.cities >= 20)].sort_values(
        "pooled_ratio", ascending=False).reset_index(drop=True)
    j["above_n"] = np.round(j.above * j.cities).astype(int)
    j["p"] = [sign_p(k, n) for k, n in zip(j.above_n, j.cities)]
    j["sig"] = j.p < 0.01
    return j


def diversity_table(Dj, labels):
    """Observed share of joining sites and neighbour diversity J per category, pooled over cities."""
    D = Dj.dropna().copy()
    D["j"] = D["mean"] * D["size"]
    D["p"] = D.pred * D["size"]
    Dg = D.groupby("c")[["j", "p", "size"]].sum()
    return pd.DataFrame({"pred": Dg.p / Dg["size"], "obs": Dg.j / Dg["size"]}).reindex(labels).dropna()


def p_region_pooled(axp, B3, f, title, ylabels):
    """One rule pooled over the cities of each region (95% interval)."""
    rows = ["All"] + REGIONS
    d = B3[B3.feature == f].set_index("region")
    conv = (lambda v: 2 ** v) if f.endswith("log2") else (lambda v: v)
    for i, g in enumerate(rows):
        if i % 2 == 1:
            axp.axhspan(i - 0.5, i + 0.5, color=GREY, linewidth=0, zorder=0)
        m, lo, hi = conv(d.pooled[g]), conv(d.lo[g]), conv(d.hi[g])
        sure = (lo > 1) or (hi < 1)
        col = (BLUE_D if m > 1 else RED_D) if sure else MUTED
        axp.plot([lo, hi], [i, i], color=col, linewidth=0.9, zorder=2, solid_capstyle="butt")
        axp.scatter([m], [i], s=11 if g == "All" else 8, marker="D" if g == "All" else "o",
                    facecolor=col if sure else WHITE, edgecolor=col, linewidth=0.6, zorder=3)
    refline(axp, x=1)
    lo, hi = conv(d.lo.min()), conv(d.hi.max())
    span = max(hi - 1, 1 - lo) * 1.12
    left, right = (1 - span * 0.35, 1 + span) if hi - 1 > 1 - lo else (1 - span, 1 + span * 0.35)
    axp.set_xlim(left, right)
    step = 0.02 if span < 0.07 else 0.05 if span < 0.16 else 0.1
    ticks = [t for t in np.round(np.arange(0.5, 1.6, step), 2) if left <= t <= right]
    axp.set_xticks(ticks, [f"{t:g}" for t in ticks])
    axp.set_ylim(len(rows) - 0.5, -0.5)
    axp.set_yticks(range(len(rows)))
    axp.set_yticklabels((["all 47 cities"] + [REGION_TEXT.get(g, g).replace("\n", " ") for g in REGIONS])
                        if ylabels else [])
    axp.set_title(title, fontsize=5.5, color=INK, pad=2.5, linespacing=1.05)
    style(axp, grid="x")
    axp.tick_params(axis="y", length=0)
    axp.spines["left"].set_visible(False)


# ============================================================================= Fig 2
def fig2(a):
    """Runs and seams: like functions stand together in two layers, runs are longer than pairs imply, and
    different functions interleave where they meet."""
    base, checks, out = a.base, a.checks, a.out
    G = read(base, "grammar/R3/_grammar_l2_labels.csv")
    T = read(base, "grammar/R3/_grammar_letters6.csv")
    P = read(base, "grammar/R3/_grammar_l2_pairs.csv")
    M = read(base, "grammar/R3/_mixing_letters6.csv")
    I = read(base, "grammar/R3/_inserts_letters6.csv")
    RL = per_city(base, "phrases/R3/*/runs.csv")
    R2 = per_city(base, "grammar/R3/*/runs_l2.csv")
    A = read(checks, "A_interleave_noise.csv")
    MS = read(base, "maps_R3/street_map_stats.csv")
    if any(x is None for x in (G, T, P, M, I, RL, R2, A, MS)):
        return
    r1, r2, r3 = 50, 46, 54                                 # row heights (mm)
    g1, g2 = 20, 22                                         # gaps between rows (mm)
    H = 8 + r1 + g1 + r2 + g2 + r3 + 9
    fig = new_fig(H)
    fy = lambda mm: mm / H                                  # mm -> figure fraction
    fx = lambda mm: mm / 180
    pts = lambda mm: mm * MM * 72
    top = 1 - fy(8)
    y1 = top - fy(r1)
    y2 = y1 - fy(g1) - fy(r2)
    y3 = y2 - fy(g2) - fy(r3)

    # ---- a: like with like in two layers
    ax = fig.add_axes([fx(13), y1, fx(84), fy(r1)])
    share = p_two_layers(ax, G)
    panel(ax, "a", "Like functions stand together, in two layers", dx=-pts(9))

    # ---- b: who stands next door (six letters) and the pairs of categories
    x0b, x1b = fx(116), fx(178)
    wm_ = fx(31)
    hm_ = wm_ * 180 / H
    axm = fig.add_axes([x0b + fx(25), top - hm_, wm_, hm_])
    p_next_door_matrix(axm, T)
    panel(axm, "b", "Who stands next door", dx=-pts(25 + 5), dy=5)
    axb = fig.add_axes([x0b - fx(4), y1 + fy(5.5), x1b - x0b + fx(4), fy(3.0)])
    p_pair_bar(axb, P)

    # ---- c: long runs against N3
    ax = fig.add_axes([fx(13), y2, fx(33), fy(r2)])
    p_long_runs(ax, RL, R2)
    panel(ax, "c", "Runs are longer than pairs imply", dx=-pts(9), dy=16)

    # ---- d: alternation and hand-over, the 15 pairs of letters
    ax = fig.add_axes([fx(65), y2, fx(27), fy(r2)])
    p_meet_pairs(ax, M)
    panel(ax, "d", "Functions interleave at seams", dx=-pts(11), dy=16)

    # ---- e: positional error
    ax = fig.add_axes([fx(109), y2, fx(31), fy(r2)])
    p_meet_noise(ax, A)
    panel(ax, "e", "Beyond positional error", dx=-pts(10), dy=16)

    # ---- f: single inserts
    wi = fx(26)
    ax = fig.add_axes([fx(152), y2 + fy(r2) - wi * 180 / H, wi, wi * 180 / H])
    p_insert_matrix(ax, I)
    panel(ax, "f", "Single inserts", dx=-pts(8), dy=16)

    # ---- g: map of runs, observed and shuffled
    city = a.map_city
    if not map_inputs(base, a.input, city):
        fig.text(0.5, y3 + fy(r3) / 2, MAP_NOTE.format(city=cname(city)), fontsize=6, color=MUTED, ha="center", va="center")
        fig.text(fx(3), y3 + fy(r3) + 13 / 72 / fig.get_figheight(), "g", fontsize=8, fontweight="bold", color=INK)
        save(fig, out, "fig2_runs_and_seams")
        return
    st = MS[MS.city == city].iloc[0]
    side = a.map_km * 1000
    cx, cy = st.window_x0 + st.window_km * 500, st.window_y0 + st.window_km * 500
    win = (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
    layers = city_layers(base, a.input, city, window=win)
    wmap, gap = fx(r3), fx(5)
    xm0 = fx(4.5)
    names = [("observed", "Observed", st.share_run_obs), ("N2", "Shuffled within each street (N2)", st.share_run_N2),
             ("N1", "Shuffled across the city (N1)", st.share_run_N1)]
    axes = []
    for k, (world, name, share_) in enumerate(names):
        ax = fig.add_axes([xm0 + k * (wmap + gap), y3, wmap, fy(r3)])
        draw_run_map(ax, layers, world, win, scalebar=500 if k == 0 else 0)
        ax.set_title(name, fontsize=6, color=INK, loc="left", pad=3)
        ax.text(1.0, 1.015, f"{share_:.1%} of streets", transform=ax.transAxes, fontsize=6, color=BLUE_D, ha="right",
                va="bottom", fontweight="bold")
        axes.append(ax)
    panel(axes[0], "g", f"Streets with a run of at least three like sites, {cname(city)}", dx=0, dy=13)
    fig.legend(handles=[Line2D([], [], color=BLUE_D, linewidth=1.6, label="run of ≥ 3 sites of the same category"),
                        Line2D([], [], color="#bdbdbd", linewidth=1.0, label="street with ≥ 3 sites"),
                        Line2D([], [], color="#dcdcdc", linewidth=0.7, label="other streets")],
               loc="upper left", bbox_to_anchor=(xm0 - fx(0.5), y3 - fy(2.0)), ncol=3, handlelength=1.6,
               columnspacing=1.6, borderaxespad=0, fontsize=5.5)
    fig.text(xm0 + 3 * wmap + 2 * gap, y3 - fy(2.2), f"{side / 1000:g} × {side / 1000:g} km of the study area; shares: all "
             f"{int(st.streets_ge3):,} streets with ≥ 3 sites, mean of {int(st.n_shuffles)} shuffles",
             fontsize=5.3, color=INK2, ha="right", va="top")
    save(fig, out, "fig2_runs_and_seams")
    return dict(share=share)


# ============================================================================= Fig 3
def fig3(a):
    """Who stands between different functions: the predefined groups and all categories, the consistency
    across cities, the flanks of commercial runs, junctions and street ends, and the exact test."""
    base, checks, out = a.base, a.checks, a.out
    Lb = read(base, "linkers/R3/_linkers_labels.csv")
    U = read(base, "joints/_units_linkers.csv")
    F = read(base, "sequence/main/R3/_flanks_consistency.csv")
    TY = per_city(base, "street_types/R3/*/types.csv")
    CS = read(base, "clear_seams/_groups.csv")
    if any(x is None for x in (Lb, U, F, TY)):
        return
    j = join_ranking(Lb)
    nrow = len(j)
    pitch = 1.9                                             # mm per category row (5 pt text)
    hrank = nrow * pitch
    hgrp = 12.0
    lead = 10.0                                             # room above the group strip (axis on top)
    H = 8 + lead + hgrp + 11 + hrank + 13
    fig = new_fig(H)
    fy = lambda mm: mm / H
    fx = lambda mm: mm / 180
    pts = lambda mm: mm * MM * 72
    top = 1 - fy(8)
    C1, C2 = 1.04, 1.72                                     # value and city-count columns of panel a (axes units)

    # ---- a: groups (top strip) and all categories (ranking)
    xa, wa = fx(38), fx(21)
    ax = fig.add_axes([xa, top - fy(lead + hgrp), wa, fy(hgrp)])
    Us = U[U.unit == "segment"]
    p_group_strip(ax, {g: Us[Us.group == g].vs_other.dropna().values for g in GROUP_KEYS},
                  lambda m: f"{(m - 1) * 100:+.1f}%".replace("-", "−"), C1, C2, 0.86, 1.14)
    tr = ax.get_yaxis_transform()
    ax.text(C1, -1.0, "median", transform=tr, fontsize=5, color=MUTED, ha="left", va="center")
    ax.text(-1.76, -1.0, "Groups", transform=tr, fontsize=5.5, color=INK, ha="left", va="center", fontweight="bold")
    ax.set_xticks([0.9, 1.0, 1.1])
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Joining two functions, relative to other\ncategories on the same streets (cities)", labelpad=3)
    ax.spines["bottom"].set_visible(False)
    ax.spines["top"].set_visible(True)
    panel_at(fig, fx(3), top + 5 / 72 / fig.get_figheight(), "a", "Standing between two functions")

    ybot = top - fy(lead + hgrp + 11 + hrank)
    ax = fig.add_axes([xa, ybot, wa, fy(hrank)])
    tr = ax.get_yaxis_transform()
    for i, r in j.iterrows():
        c, ce = gcol(r.label)
        if i % 2 == 0:
            ax.add_patch(Rectangle((-1.78, i - 0.5), 1.78 + C2 + 0.02, 1.0, transform=tr, facecolor=GREY,
                                   edgecolor="none", clip_on=False, zorder=0))
        ax.plot([1, r.pooled_ratio], [i, i], color=ce if GROUP_OF.get(r.label) else MID, linewidth=0.9, zorder=2,
                solid_capstyle="butt")
        ax.scatter([r.pooled_ratio], [i], s=9, facecolor=c, edgecolor=ce, linewidth=0.4, zorder=3)
        w = "bold" if r.sig else "normal"
        ax.text(-0.06, i, lab(r.label), transform=tr, fontsize=5, color=INK, ha="right", va="center", fontweight=w)
        ax.text(C1, i, f"{r.pooled_ratio:.3f}", transform=tr, fontsize=5, color=INK, ha="left", va="center",
                fontweight=w)
        ax.text(C2, i, f"{r.above_n}/{r.cities}", transform=tr, fontsize=5, color=INK if r.sig else INK2, ha="right",
                va="center", fontweight=w)
    ax.text(C1, -1.2, "O / N2", transform=tr, fontsize=5, color=MUTED, ha="left", va="center")
    ax.text(C2, -1.2, "cities > 1", transform=tr, fontsize=5, color=MUTED, ha="right", va="center")
    refline(ax, x=1)
    ax.set_xlim(0.9, 1.06)
    ax.set_ylim(nrow - 0.5, -0.5)
    ax.set_yticks([])
    ax.set_xticks([0.9, 0.95, 1.0, 1.05], ["0.90", "0.95", "1", "1.05"])
    ax.set_xlabel(f"Joining two functions, O / N2\n(pooled; {nrow} categories in ≥ 20 cities)")
    style(ax, grid="x")
    ax.spines["left"].set_visible(False)
    ax.text(-1.76, -1.2, "Categories", transform=tr, fontsize=5.5, color=INK, ha="left", va="center",
            fontweight="bold")
    n_up, n_dn = int((j.sig & (j.pooled_ratio > 1)).sum()), int((j.sig & (j.pooled_ratio < 1)).sum())
    ax.text(-1.76, -2.75, f"bold: sign test across cities, P < 0.01 ({n_up} above, {n_dn} below)", transform=tr,
            fontsize=5, color=INK2, ha="left", va="center")

    # ---- b: consistency across cities
    xb, wb, hb, ob = fx(94), fx(37), 44, 9.0
    ax = fig.add_axes([xb, top - fy(ob + hb), wb, fy(hb)])
    refline(ax, x=1)
    ax.axhline(50, color=MUTED, linewidth=0.8, zorder=1)
    order = pd.concat([j[~j.sig], j[j.sig]])
    for _, r in order.iterrows():
        c, ce = gcol(r.label)
        if not GROUP_OF.get(r.label) and r.sig:
            c, ce = "#b4b4b4", "#7d7d7d"
        ax.scatter([r.pooled_ratio], [r.above * 100], s=11, facecolor=c if r.sig else WHITE, edgecolor=ce,
                   linewidth=0.5, zorder=4 if r.sig else 2)
    named = ["sport_or_fitness_facility", "personal_or_beauty_service", "wellness_service",
             "social_or_community_service", "civic_organization", "restaurant", "alcoholic_beverage_venue",
             "convenience_store", "casual_eatery", "non_alcoholic_beverage_venue"]
    jn = j[j.label.isin(named)]
    up = jn[jn.pooled_ratio > 1].sort_values("above", ascending=False)
    dn = jn[jn.pooled_ratio < 1].sort_values("above", ascending=False)
    short = {"social_or_community_service": "community service", "sport_or_fitness_facility": "fitness facility",
             "sport_or_recreation_club": "recreation club", "personal_or_beauty_service": "beauty and personal care",
             "travel_and_transportation": "travel (general)", "non_alcoholic_beverage_venue": "café or drinks venue"}
    nm = lambda x: short.get(x, lab(x))
    for d, x_t, y0, step, ha, rel in ((up, 0.9045, 94.0, -6.3, "left", (1.0, 0.5)), (dn, 1.0555, 43.0, -7.4, "right", (0.0, 0.5))):
        for k, (_, r) in enumerate(d.iterrows()):
            ax.annotate(nm(r.label), (r.pooled_ratio, r.above * 100), xytext=(x_t, y0 + k * step), textcoords="data",
                        fontsize=5, color=INK, ha=ha, va="center", zorder=5,
                        arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.35, shrinkA=1.0, shrinkB=2.0,
                                        relpos=rel))
    ax.set_xlim(0.90, 1.06)
    ax.set_ylim(2, 100)
    ax.set_xticks([0.9, 0.95, 1.0, 1.05], ["0.90", "0.95", "1", "1.05"])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Joining two functions, O / N2 (pooled)")
    ax.set_ylabel("Cities in which the category\nis above 1 (%)")
    style(ax, grid="both")
    ax.legend(handles=[Line2D([], [], marker="o", linestyle="", markerfacecolor="#b4b4b4", markeredgecolor="#7d7d7d",
                              markeredgewidth=0.5, markersize=3.4, label="sign test, P < 0.01"),
                       Line2D([], [], marker="o", linestyle="", markerfacecolor=WHITE, markeredgecolor="#b9b9b9",
                              markeredgewidth=0.5, markersize=3.4, label="not significant")],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handletextpad=0.1, columnspacing=0.8,
              borderaxespad=0.15)
    panel_at(fig, fx(84), top + 5 / 72 / fig.get_figheight(), "b", "The same categories in city after city")

    # ---- c: flanks of commercial runs
    nf = flank_rows(F)
    pc = 2.3
    hc = nf * pc
    xc, wc = fx(160), fx(12.5)
    ax = fig.add_axes([xc, top - fy(hc), wc, fy(hc)])
    p_flanks(ax, F, wide=1.44, left=-2.12)
    ax.set_xlabel("Beside a run of ≥ 3 shopping or\nfood sites, relative to elsewhere\non the same street", x=0.1)
    panel(ax, "c", "Beside commercial runs", dx=-pts(160 - 134))
    hs = group_handles() + [Line2D([], [], marker="o", linestyle="", markerfacecolor=WHITE, markeredgecolor="#b9b9b9",
                                   markeredgewidth=0.5, markersize=3.6, label="c: fewer than 20 cities")]
    lg = fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(fx(141), top - fy(hc) - fy(17)), ncol=1,
                    handletextpad=0.2, borderaxespad=0, labelspacing=0.45, title="Groups defined before ranking",
                    title_fontsize=5.5, alignment="left")
    lg.get_title().set_color(INK)

    # ---- d: junctions and street ends, by type of street
    hd = 50
    yd = top - fy(ob + hb) - fy(27) - fy(hd)
    xd, wd = fx(102), fx(14)
    ax = fig.add_axes([xd, yd, wd, fy(hd)])
    p_junctions(ax, TY, head_x=-fx(18) / wd)
    panel(ax, "d", "Corners and street ends", dx=-pts(18), dy=24)

    # ---- e: exact test at clear seams (one site between two runs of other functions)
    if CS is not None:
        he = 12.0
        xe, we = fx(114), fx(24)
        ax = fig.add_axes([xe, ybot, we, fy(he)])
        g = (CS[CS.test == "T1_wedge"] if "test" in CS else CS)
        g = g[g.k == 1]
        vals = {k: (lambda d: (d.O / d.E)[d.E >= 5].values)(g[g.group == k]) for k in GROUP_KEYS}
        pooled = {k: g[g.group == k].O.sum() / g[g.group == k].E.sum() for k in GROUP_KEYS}
        p_group_strip(ax, vals, lambda m: f"{m:.3f}", 1.06, 1.86, 0.86, 1.14, seed=90, summary=pooled)
        ax.text(1.06, -1.0, "pooled", transform=ax.get_yaxis_transform(), fontsize=5, color=MUTED, ha="left", va="center")
        ax.set_xticks([0.9, 1.0, 1.1])
        ax.set_xlabel("One site between runs of two other functions,\nobserved / expected (exact; cities)")
        panel_at(fig, fx(84), ybot + fy(he) + 12 / 72 / fig.get_figheight(), "e", "Exact test at clear seams")
    save(fig, out, "fig3_between_functions")


# ============================================================================= Fig 4
def fig4(a):
    """Generalists, hidden from counts and centrality: neighbour diversity predicts joining, the shuffle that
    keeps every pair reproduces every category, centrality follows counts and joining follows neither."""
    from scipy.stats import spearmanr
    base, checks, out = a.base, a.checks, a.out
    Lb = read(base, "linkers/R3/_linkers_labels.csv")
    U = read(base, "joints/_units_linkers.csv")
    N = read(base, "networks/R3/_labels.csv")
    NC = read(base, "networks/R3/_cities.csv")
    NG = read(base, "networks/R3/_groups.csv")
    Dj = read(checks, "D_join_prob.csv")
    if any(x is None for x in (Lb, U, N, NC, NG, Dj)):
        return
    j = join_ranking(Lb)
    r1, r2, g1 = 46.0, 42.0, 21.0
    H = 8 + r1 + g1 + r2 + 15
    fig = new_fig(H)
    fy = lambda mm: mm / H
    fx = lambda mm: mm / 180
    pts = lambda mm: mm * MM * 72
    top = 1 - fy(8)
    y1 = top - fy(r1)
    y2 = y1 - fy(g1) - fy(r2)

    # ---- a: neighbour diversity predicts joining
    ax = fig.add_axes([fx(14), y1, fx(46), fy(r1)])
    Dp = diversity_table(Dj, j.label)
    rho = spearmanr(Dp.pred, Dp.obs).correlation
    lo, hi = 0.69, 0.875
    ax.set_xlim(0.745, 0.875)
    ax.set_ylim(lo, 0.835)
    ax.plot([lo, hi], [lo, hi], color=LINE, linewidth=0.7, zorder=1)
    p0, p1 = ax.transData.transform([(0.75, 0.75), (0.80, 0.80)])
    ax.text(0.752, 0.754, "observed = J", fontsize=5, color=MUTED, ha="left", va="bottom",
            rotation=np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0])), rotation_mode="anchor")
    order = [l for l in Dp.index if not GROUP_OF.get(l)] + [l for l in Dp.index if GROUP_OF.get(l)]
    for l in order:
        c, ce = gcol(l)
        ax.scatter([Dp.pred[l]], [Dp.obs[l]], s=10, facecolor=c, edgecolor=ce, linewidth=0.4, zorder=3 if GROUP_OF.get(l) else 2)
    show = {"personal_or_beauty_service": (0.872, 0.746, "right"), "convenience_store": (0.872, 0.733, "right"),
            "restaurant": (0.797, 0.713, "left"), "sport_or_recreation_club": (0.846, 0.829, "right"),
            "financial_service": (0.872, 0.720, "right")}
    for l, (tx, ty, ha) in show.items():
        if l in Dp.index:
            ax.annotate(lab(l), (Dp.pred[l], Dp.obs[l]), xytext=(tx, ty), textcoords="data", fontsize=5,
                        color=INK2, ha=ha, va="center", zorder=5,
                        arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.4, shrinkA=1.5, shrinkB=2.2))
    ax.text(0.97, 0.04, f"Spearman ρ = {rho:.2f}\n{len(Dp)} categories", transform=ax.transAxes, fontsize=5.5,
            color=INK, ha="right", va="bottom", linespacing=1.3)
    ax.set_xticks([0.76, 0.80, 0.84])
    ax.set_xlabel("Neighbour diversity, J (equation 5)")
    ax.set_ylabel("Observed share of sites that join\ntwo different functions")
    style(ax, grid="both")
    panel(ax, "a", "Diverse neighbours, more joining", dx=-pts(11), dy=8)

    # ---- b: against the shuffle that keeps every pair of neighbours, no category stands out
    ax = fig.add_axes([fx(84), y1, fx(36), fy(r1)])
    j3 = Lb[(Lb.measure == "joins") & (Lb.null == "N3")].set_index("label").pooled_ratio.reindex(j.label)
    v2, v3 = j.pooled_ratio.values, j3.values
    grouped = j.label.map(lambda l: bool(GROUP_OF.get(l))).values
    for is_g in (False, True):
        for l, x2, x3 in zip(j.label[grouped == is_g], v2[grouped == is_g], v3[grouped == is_g]):
            c, ce = gcol(l)
            ax.plot([x2, x3], [1, 0], color=ce if is_g else MID, linewidth=0.55 if is_g else 0.4, zorder=3 if is_g else 1,
                    alpha=1.0 if is_g else 0.9)
            ax.scatter([x2, x3], [1, 0], s=8, facecolor=c, edgecolor=ce, linewidth=0.35, zorder=4 if is_g else 2)
    refline(ax, x=1, z=0)
    for y_, v, va, dy in ((1, v2, "bottom", 0.085), (0, v3, "top", -0.085)):
        ax.text(0.5, y_ + dy, f"{np.nanmin(v):.3f} to {np.nanmax(v):.3f}  (s.d. {np.nanstd(v, ddof=1):.3f})",
                transform=ax.get_yaxis_transform(), fontsize=5.5, color=INK, ha="center", va=va)
    ax.set_xlim(0.9, 1.06)
    ax.set_ylim(-0.3, 1.3)
    ax.set_yticks([1, 0], ["shuffled within\neach street (N2)", "shuffled, every\npair kept (N3)"])
    ax.set_xticks([0.9, 0.95, 1.0, 1.05], ["0.90", "0.95", "1", "1.05"])
    ax.set_xlabel(f"Joining two functions, observed / shuffled\n(pooled; {len(j)} categories)")
    style(ax, grid="x")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    panel(ax, "b", "With every pair kept, no category stands out", dx=-pts(21), dy=8)

    # ---- c: the four groups on counts, centrality and joining
    xc, cw, ch = 150.0, 9.3, 7.2
    ncol_, nrow_ = 3, len(GROUP_KEYS)
    ax = fig.add_axes([fx(xc), top - fy(11 + nrow_ * ch), fx(ncol_ * cw), fy(nrow_ * ch)])
    Us = U[U.unit == "segment"]
    ng = NG.set_index("group")
    for i, g in enumerate(GROUP_KEYS):
        v = Us[Us.group == g].vs_other.dropna().values
        cells = [(ng.sites_pct[g], f"{ng.sites_pct[g] * 100:.0f}", ng.sites_vs_other[g].replace(":", " : ")),
                 (ng.betweenness_binary_pct[g], f"{ng.betweenness_binary_pct[g] * 100:.0f}",
                  ng.betweenness_binary_vs_other[g].replace(":", " : ")),
                 (0.5 + (np.median(v) - 1) / 0.05 * 0.5, f"{(np.median(v) - 1) * 100:+.1f}%".replace("-", "−"),
                  f"{int((v > 1).sum())} : {int((v < 1).sum())}")]
        for k, (shade, big, small) in enumerate(cells):
            shade = float(np.clip(shade, 0, 1))
            ax.add_patch(Rectangle((k + 0.03, i + 0.05), 0.94, 0.90, facecolor=DIVERGING(shade), edgecolor="none"))
            strong = abs(shade - 0.5) > 0.36
            ax.text(k + 0.5, i + 0.36, big, ha="center", va="center", fontsize=6, color=WHITE if strong else INK)
            ax.text(k + 0.5, i + 0.73, small, ha="center", va="center", fontsize=5, color=WHITE if strong else INK2)
        ax.text(-0.42, i + 0.5, GROUP_TEXT[g], fontsize=5.5, color=INK, ha="right", va="center")
        ax.scatter([-0.2], [i + 0.5], s=10, marker="o", facecolor=GROUP_COLOR[g], edgecolor=GROUP_EDGE[g],
                   linewidth=0.4, clip_on=False, zorder=5)
    ax.set_xlim(0, ncol_)
    ax.set_ylim(nrow_, 0)
    ax.set_xticks(np.arange(ncol_) + 0.5, ["number\nof sites", "between-\nness", "joining two\nfunctions"], fontsize=5.5,
                  linespacing=1.0)
    ax.xaxis.tick_top()
    ax.set_yticks([])
    ax.tick_params(length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(ncol_, nrow_ + 0.3, "Sites and betweenness (raw network): median\npercentile within a city. Joining: against the\n"
            "other categories of the same streets.\nSmall: cities above : below the other categories.",
            fontsize=5, color=INK2, ha="right", va="top", linespacing=1.25)
    panel_at(fig, fx(125), top + 8 / 72 / fig.get_figheight(), "c", "Common and central, yet not in between")

    # ---- d: raw centrality follows the number of sites
    n = N.dropna(subset=["joins_N2"])
    ws = 42.0
    xs = [14.0, 76.0, 123.0]

    def cloud(ax, xcol, ycol, yscale=1.0):
        order = pd.concat([n[~n.label.isin(GROUP_OF)], n[n.label.isin(GROUP_OF)]])
        for _, r in order.iterrows():
            c, ce = gcol(r.label)
            ax.scatter([r[xcol] * 100], [r[ycol] * yscale], s=8, facecolor=c, edgecolor=ce, linewidth=0.35,
                       zorder=3 if GROUP_OF.get(r.label) else 2)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        style(ax, grid="both")

    ax = fig.add_axes([fx(xs[0]), y2, fx(ws), fy(r2)])
    ax.plot([0, 100], [0, 100], color=LINE, linewidth=0.7, zorder=1)
    cloud(ax, "sites_pct", "betweenness_binary_pct", 100.0)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Number of sites\n(percentile within city)")
    ax.set_ylabel("Betweenness, raw network\n(percentile within city)")
    rc = NC.rho_betweenness_binary_sites
    ax.text(0.04, 0.96, f"Spearman ρ = {rc.median():.2f}\n(median of {len(rc)} cities)", transform=ax.transAxes,
            fontsize=5.5, color=INK, ha="left", va="top", linespacing=1.3)
    for l, (tx, ty, ha) in {"restaurant": (74, 96, "right"), "personal_or_beauty_service": (98, 38, "right"),
                            "convenience_store": (98, 22, "right")}.items():
        r = n[n.label == l]
        if len(r):
            ax.annotate(lab(l), (r.sites_pct.iloc[0] * 100, r.betweenness_binary_pct.iloc[0] * 100), xytext=(tx, ty),
                        textcoords="data", fontsize=5, color=INK2, ha=ha, va="center", zorder=5, path_effects=HALO,
                        arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.4, shrinkA=1.5, shrinkB=2.2))
    panel(ax, "d", "Centrality follows counts", dx=-pts(11), dy=8)

    # ---- e: joining two functions follows neither
    for k, (col, xl) in enumerate((("sites_pct", "Number of sites\n(percentile within city)"),
                                   ("betweenness_binary_pct", "Betweenness, raw network\n(percentile within city)"))):
        ax = fig.add_axes([fx(xs[1 + k]), y2, fx(ws), fy(r2)])
        r_ = spearmanr(n[col], n.joins_N2).correlation
        cloud(ax, col, "joins_N2")
        refline(ax, y=1)
        ax.text(0.97, 0.95, f"Spearman ρ = {r_:.2f}".replace("-", "−"), transform=ax.transAxes, fontsize=5.5, color=INK,
                ha="right", va="top")
        ax.set_ylim(0.86, 1.18)
        ax.set_yticks([0.9, 1.0, 1.1])
        ax.set_xlabel(xl)
        if k == 0:
            ax.set_ylabel("Joining two functions,\nO / N2")
            panel(ax, "e", f"Standing between functions follows neither ({len(n)} categories)", dx=-pts(11), dy=8)
        else:
            ax.set_yticklabels([])
    lg = fig.legend(handles=group_handles(), loc="lower left", bbox_to_anchor=(fx(14), fy(1.2)), ncol=5,
                    handletextpad=0.2, borderaxespad=0, columnspacing=1.6)
    save(fig, out, "fig4_generalists_hidden")
    return dict(rho=rho)


# ============================================================================= Fig 5
def fig5(a):
    """Regions and robustness: the direction of every rule across cities, the rules of mixing pooled by
    region, equal density, the reliability of city values, and other definitions and sources."""
    base, checks, out = a.base, a.checks, a.out
    Uv = read(base, "dialects/_universality.csv")
    B1 = read(checks, "B1_reliability.csv")
    B2 = read(checks, "B2_thinned.csv")
    B3 = read(checks, "B3_region_pooled.csv")
    RC = read(base, "sequence/_robustness_cities.csv")
    UN = read(base, "joints/_units_comparison.csv")
    SD = read(base, "joints/_sides_comparison.csv")
    OS = read(base, "osm/_comparison.csv")
    if any(x is None for x in (Uv, B1, B2, B3, RC, UN, SD, OS)):
        return
    fam = B1.set_index("feature").family
    sort_f = [f for f in Uv.feature if fam[f] == "sorting"]
    mix_f = [f for f in Uv.feature if fam[f] == "mixing"]
    FAM_FILL = {"sorting": BLUE, "mixing": LILAC}
    FAM_EDGE = {"sorting": BLUE_D, "mixing": LILAC_D}

    r1, r2, r3 = 56.0, 37.0, 46.0                            # row heights (mm)
    g1, g2 = 26.0, 23.0
    H = 8 + r1 + g1 + r2 + g2 + r3 + 11
    fig = new_fig(H)
    fy = lambda mm: mm / H
    fx = lambda mm: mm / 180
    pts = lambda mm: mm * MM * 72
    top = 1 - fy(8)

    # ---------------------------------------------------------------- a: cities on the side of each rule
    xa, wa = fx(57), fx(22)
    ax = fig.add_axes([xa, top - fy(r1), wa, fy(r1)])
    tr = ax.get_yaxis_transform()
    U = Uv.set_index("feature")
    y = 0.0
    for name, feats in (("Sorting", sort_f), ("Mixing", mix_f)):
        ax.text(-fx(54) / wa, y, name, transform=tr, fontsize=5.5, fontweight="bold", color=INK, ha="left", va="center")
        if name == "Sorting":
            ax.text(1.0, y, "cities on the side of the rule", transform=tr, fontsize=5, color=MUTED, ha="right",
                    va="center")
        y += 1.0
        for f in feats:
            r = U.loc[f]
            ax.text(-0.05, y, FEATURE_TEXT[f], transform=tr, fontsize=5.5, color=INK, ha="right", va="center")
            n = int(r.cities)
            if r.direction in ("above", "below"):
                k = int(r.above if r.direction == "above" else r.below)
                ax.barh(y, n, height=0.62, color=GREY, zorder=1)
                ax.barh(y, k, height=0.62, color=FAM_FILL[fam[f]], edgecolor=FAM_EDGE[fam[f]], linewidth=0.4, zorder=2)
                ax.text(1.05, y, f"{k}/{n}", transform=tr, fontsize=5.5, color=INK, ha="left", va="center")
            else:
                ax.text(0.0, y, " a share; no null model", transform=tr, fontsize=5, color=MUTED, ha="left",
                        va="center")
            y += 1.0
        y += 0.5
    ax.set_xlim(0, 47)
    ax.set_ylim(y - 1.0, -0.6)
    bare(ax)
    panel_at(fig, fx(3), top + 5 / 72 / fig.get_figheight(), "a", "The same direction in almost every city")

    # ---------------------------------------------------------------- b: rules of mixing pooled by region
    feats = ["interleave_log2", "inserts", "long_blocks", "link_personal", "link_public", "link_commerce"]
    title = {"interleave_log2": "alternation /\nhand-over", "inserts": "single inserts\nA-x-A", "long_blocks":
             "runs of at least\n5 sites", "link_personal": "personal services\njoin two functions",
             "link_public": "small public services\njoin two functions", "link_commerce":
             "everyday commerce\njoins two functions"}
    hp = 7 * 2.45
    x0, wp, gp = fx(118), fx(17.5), fx(3.5)
    ytops = [top - fy(8.0), top - fy(8.0) - fy(hp) - fy(14.5)]
    for k, f in enumerate(feats):
        axp = fig.add_axes([x0 + (k % 3) * (wp + gp), ytops[k // 3] - fy(hp), wp, fy(hp)])
        p_region_pooled(axp, B3, f, title[f], ylabels=(k % 3 == 0))
    fig.text(x0 + 1.5 * wp + gp, ytops[1] - fy(hp) - fy(5.0), "Observed / null model, cities of a region pooled\n"
             "(line: 95% interval; grey: the interval includes 1)", fontsize=6, color=INK2, ha="center", va="top",
             linespacing=1.25)
    panel_at(fig, x0 - fx(27), top + 5 / 72 / fig.get_figheight(), "b", "Rules of mixing, pooled by region")

    # ---------------------------------------------------------------- c: thinning to equal density
    yb = top - fy(r1 + g1 + r2)
    hb = r2
    xc, wc = fx(27), fx(27)
    for k, (f, xl, fmt, scale, lim, ticks) in enumerate((
            ("like_order", "Like functions next door,\nO / N2", "{:.2f}", 1.0, (1.03, 1.30), [1.1, 1.2, 1.3]),
            ("info_order", "Order share of neighbour\ninformation, φ (%)", "{:.0f}", 100.0, (14, 40), [20, 30, 40]))):
        ax = fig.add_axes([xc + k * (wc + fx(15)), yb, wc, fy(hb)])
        tr = ax.get_yaxis_transform()
        full = B2[(B2.feature == f) & (B2.version == "full")].iloc[0]
        thin = B2[(B2.feature == f) & (B2.version == "thinned")].iloc[0]
        for i, g in enumerate(REGIONS):
            if i % 2 == 0:
                ax.add_patch(Rectangle((0, i - 0.5), 1.36, 1.0, transform=tr, facecolor=GREY, edgecolor="none",
                                       clip_on=False, zorder=0))
            v0, v1 = full[g] * scale, thin[g] * scale
            ax.plot([v0, v1], [i, i], color=LINE, linewidth=0.9, zorder=2)
            ax.scatter([v0], [i], s=11, facecolor=WHITE, edgecolor=INK2, linewidth=0.6, zorder=3)
            ax.scatter([v1], [i], s=11, facecolor=BLUE, edgecolor=BLUE_D, linewidth=0.6, zorder=4)
            pc_ = "%" if scale > 1 else ""
            ax.text(1.34, i, f"{fmt.format(v0)}{pc_} → {fmt.format(v1)}{pc_}", transform=tr, fontsize=5.5, color=INK,
                    ha="right", va="center")
        ax.set_ylim(len(REGIONS) - 0.5, -0.5)
        ax.set_yticks(range(len(REGIONS)), [REGION_TEXT.get(g, g) for g in REGIONS] if k == 0 else [""] * 6)
        ax.set_xlim(*lim)
        ax.set_xticks(ticks)
        ax.set_xlabel(xl)
        style(ax, grid="x")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        pf = lambda p: f"{p:.4f}".rstrip("0") if p < 0.001 else f"{p:.3f}".rstrip("0") if p < 0.01 else f"{p:.2f}"
        ax.text(0.68, 1.03, f"between regions: {full.share:.0%} → {thin.share:.0%} of the variance\n"
                f"(P = {pf(full.p)} → {pf(thin.p)})", transform=ax.transAxes, fontsize=5, color=INK, ha="center",
                va="bottom", linespacing=1.2)
        if k == 0:
            panel_at(fig, fx(3), yb + fy(hb) + 25 / 72 / fig.get_figheight(), "c", "After thinning to equal density")
            fig.legend(handles=[Line2D([], [], marker="o", linestyle="", markerfacecolor=WHITE, markeredgecolor=INK2,
                                       markeredgewidth=0.6, markersize=3.4, label="all places"),
                                Line2D([], [], marker="o", linestyle="", markerfacecolor=BLUE, markeredgecolor=BLUE_D,
                                       markeredgewidth=0.6, markersize=3.4, label="thinned to 17.4 places per km")],
                       loc="lower left", bbox_to_anchor=(fx(52), yb + fy(hb) + 24.5 / 72 / fig.get_figheight()), ncol=2,
                       handletextpad=0.1, columnspacing=0.9, borderaxespad=0)

    # ---------------------------------------------------------------- d: split-half reliability
    xd, wd = fx(146), fx(22)
    ax = fig.add_axes([xd, yb, wd, fy(hb)])
    tr = ax.get_yaxis_transform()
    R = B1.set_index("feature")
    y = 0.0
    for name, feats_ in (("sorting", sort_f), ("mixing", mix_f)):
        fs_ = sorted(feats_, key=lambda f: -R.reliability_full[f])
        med = np.median(R.reliability_full[fs_])
        ax.plot([med, med], [y - 0.5, y + len(fs_) - 0.5], color=FAM_EDGE[name], linewidth=0.8, zorder=1,
                linestyle=(0, (2.2, 1.6)))
        for f in fs_:
            v = R.reliability_full[f]
            ax.plot([0, v], [y, y], color=MID, linewidth=0.6, zorder=2)
            ax.scatter([v], [y], s=10, facecolor=FAM_FILL[name], edgecolor=FAM_EDGE[name], linewidth=0.5, zorder=3)
            ax.text(-0.07, y, FEATURE_SHORT[f], transform=tr, fontsize=5, color=INK, ha="right", va="center")
            ax.text(1.42, y, f"{v:.2f}".replace("-", "−"), transform=tr, fontsize=5, color=INK2, ha="right", va="center")
            y += 1.0
        ax.text(1.42, y - 0.15, f"median {med + 1e-9:.2f}", transform=tr, fontsize=5, color=FAM_EDGE[name], ha="right",
                va="center", fontweight="bold")
        y += 1.6
    refline(ax, x=0)
    ax.set_xlim(-0.68, 1.05)
    ax.set_ylim(y - 1.0, -0.7)
    ax.set_yticks([])
    ax.set_xticks([-0.5, 0, 0.5, 1.0], ["−0.5", "0", "0.5", "1"])
    ax.set_xlabel("Split-half reliability\n(Spearman–Brown)")
    style(ax, grid="x")
    ax.spines["left"].set_visible(False)
    panel_at(fig, fx(113), yb + fy(hb) + 25 / 72 / fig.get_figheight(), "d", "Reliability of city values")
    fig.legend(handles=[Line2D([], [], marker="o", linestyle="", markerfacecolor=FAM_FILL[n_], markeredgecolor=FAM_EDGE[n_],
                               markeredgewidth=0.5, markersize=3.4, label=n_) for n_ in ("sorting", "mixing")],
               loc="lower left", bbox_to_anchor=(fx(152), yb + fy(hb) + 24.5 / 72 / fig.get_figheight()), ncol=2,
               handletextpad=0.1, columnspacing=0.8, borderaxespad=0)

    # ---------------------------------------------------------------- e (left): variants of sites, labels, streets
    ye = fy(11)
    RC = RC.copy()
    RC["key"] = RC.config + "|" + RC.run.astype(str)
    main = RC[RC.key == "main|R3"].set_index("city")
    groups = [("Sites and labels (51 cities)",
               [("main|R0", "sites: no merging"), ("main|R1", "sites: places within 1 m"),
                ("main|R10", "sites: places within 10 m"), ("main|R3_conf0.5", "confidence of at least 0.5"),
                ("main|R3_generic_leaf", "generic labels removed")]),
              ("Streets and buffers (12 cities)",
               [("buf_x0.5|R3", "buffers × 0.5"), ("buf_x0.75|R3", "buffers × 0.75"), ("buf_x1.25|R3", "buffers × 1.25"),
                ("buf_uniform25|R3", "uniform buffer of 25 m"), ("buf_uniform50|R3", "uniform buffer of 50 m"),
                ("with_motorway_trunk|R3", "motorways and trunk roads added"), ("with_service|R3", "service roads added"),
                ("conf_0.5|R3", "confidence of at least 0.5"), ("conf_0.7|R3", "confidence of at least 0.7"),
                ("no_stack_filter|R3", "stacked places kept"), ("assign_all|R3", "places assigned to all buffers")])]
    nrow = sum(len(g[1]) for g in groups) + len(groups) + 0.5
    xe, we = fx(37), fx(19)
    for k, (col, xl, scale, lim, ticks, ref) in enumerate((
            ("same_l2", "Like functions next\ndoor, O / N2", 1.0, (0.985, 1.24), [1.0, 1.1, 1.2], 1.0),
            ("order_l2", "Order share of\ninformation, φ (%)", 100.0, (0, 45), [0, 20, 40], None))):
        ax = fig.add_axes([xe + k * (we + fx(4)), ye, we, fy(r3)])
        tr = ax.get_yaxis_transform()
        y = 0.0
        for name, items in groups:
            if k == 0:
                ax.text(-fx(34) / we, y, name, transform=tr, fontsize=5.5, fontweight="bold", color=INK, ha="left",
                        va="center")
            y += 1.0
            for key, text in items:
                d = RC[RC.key == key].set_index("city")
                both = d.index.intersection(main.index)
                v, m = d.loc[both, col].median() * scale, main.loc[both, col].median() * scale
                if int(y) % 2 == 0:
                    ax.axhspan(y - 0.5, y + 0.5, color=GREY, linewidth=0, zorder=0)
                ax.plot([m, v], [y, y], color=LINE, linewidth=0.8, zorder=2)
                ax.plot([m, m], [y - 0.3, y + 0.3], color=INK2, linewidth=0.8, zorder=3, solid_capstyle="butt")
                ax.scatter([v], [y], s=10, facecolor=BLUE, edgecolor=BLUE_D, linewidth=0.5, zorder=4)
                if k == 0:
                    ax.text(-0.06, y, text, transform=tr, fontsize=5, color=INK, ha="right", va="center")
                y += 1.0
            y += 0.5
        if ref is not None:
            refline(ax, x=ref)
        ax.set_xlim(*lim)
        ax.set_ylim(nrow - 0.6, -0.6)
        ax.set_yticks([])
        ax.set_xticks(ticks)
        ax.set_xlabel(xl)
        style(ax, grid="x")
        ax.spines["left"].set_visible(False)
        if k == 0:
            panel_at(fig, fx(3), ye + fy(r3) + 9 / 72 / fig.get_figheight(), "e",
                     "The results under other definitions of sites, labels, streets and sources")
            ax.legend(handles=[Line2D([], [], marker="|", linestyle="", color=INK2, markersize=4.5, markeredgewidth=0.8,
                                      label="main specification, same cities"),
                               Line2D([], [], marker="o", linestyle="", markerfacecolor=BLUE, markeredgecolor=BLUE_D,
                                      markeredgewidth=0.5, markersize=3.4, label="variant")],
                      loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handletextpad=0.1, columnspacing=0.8,
                      borderaxespad=0.2)

    # ---------------------------------------------------------------- e (right): units, sides, second source
    meas = [("like_l2_next_door", "like functions next door", "N2"), ("pair_BF", "food next to business services", "N2"),
            ("pair_CF", "food next to civic", "N2"), ("local_div5_vs_N2", "local diversity, 5 sites", "N2"),
            ("runs_ge5_vs_N3", "runs of at least 5 sites", "N3"), ("interleave_vs_N3", "alternation A-B-A-B", "N3"),
            ("handover_vs_N3", "hand-over A-A-B-B", "N3"), ("inserts_vs_N3", "single inserts A-x-A", "N3"),
            ("j2_vs_N3", "order beyond pairs, J2", "N3"),
            ("between_personal_services", "personal services join two", "N2"),
            ("between_small_public_services", "small public services join two", "N2"),
            ("between_everyday_commerce", "everyday commerce joins two", "N2")]
    seg = UN[UN.source == "segment"]
    cols = [("main", seg), ("junction to\njunction", UN[UN.source == "j2j"]), ("joined\nstraight on", UN[UN.source == "stroke"]),
            ("two sides\napart", SD), ("Overture", OS[OS.source == "overture"]), ("Open-\nStreetMap", OS[OS.source == "osm"])]
    A = np.array([[np.log2(d[m].median()) for _, d in cols] for m, _, _ in meas])
    xm, cw = fx(124), 8.6
    ax = fig.add_axes([xm, ye, fx(cw * 6.3), fy(r3)])
    vmax = np.log2(1.15)
    xs = [0, 1, 2, 3, 4.3, 5.3]                              # the six-city pair stands apart
    for i in range(len(meas)):
        for j in range(len(cols)):
            v = A[i, j]
            ax.add_patch(Rectangle((xs[j] + 0.04, i + 0.06), 0.92, 0.88, facecolor=DIVERGING((np.clip(v, -vmax, vmax) +
                         vmax) / (2 * vmax)), edgecolor="none"))
            ax.text(xs[j] + 0.5, i + 0.5, f"{(2 ** v - 1) * 100:+.1f}".replace("-", "−"), ha="center", va="center",
                    fontsize=5, color=WHITE if abs(v) >= 0.8 * vmax else INK)
    ax.set_xlim(0, 6.3)
    ax.set_ylim(len(meas), 0)
    ax.set_xticks([x + 0.5 for x in xs], [c for c, _ in cols], fontsize=5, linespacing=1.0)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(meas)) + 0.5, [f"{t}  ({n})" for _, t, n in meas], fontsize=5)
    ax.tick_params(length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    yb_ = len(meas) + 0.25
    for x_0, x_1, text in ((0.04, 3.96, "51 cities"), (4.34, 6.26, "6 cities")):
        ax.plot([x_0, x_1], [yb_, yb_], color=LINE, linewidth=0.6, clip_on=False)
        ax.text((x_0 + x_1) / 2, yb_ + 0.2, text, fontsize=5, color=INK2, ha="center", va="top")
    ax.text(6.26, yb_ + 1.15, "Cells: departure from the null model named in brackets (%), median city", fontsize=5.5, color=INK2,
            ha="right", va="top")
    save(fig, out, "fig5_regions_robustness")



def letter_of(l1):
    """Six letters from the level-1 domain (as in s12_beyond_pairs)."""
    return LETTERS[L1_LETTER.get(l1, 5)]


def tile(ax, x, y, letter, size=3.0, text=True, fs=5.5, lw=0.5, strong=False, alpha=1.0):
    """One site: a rounded square in the colour of its letter (x, y: centre, in the units of the axes)."""
    r = size * 0.16
    ax.add_patch(FancyBboxPatch((x - size / 2 + r, y - size / 2 + r), size - 2 * r, size - 2 * r,
                                boxstyle=f"round,pad={r},rounding_size={r}", facecolor=LETTER_FILL[letter],
                                edgecolor=INK if strong else LETTER_EDGE[letter], linewidth=1.0 if strong else lw,
                                alpha=alpha, zorder=3))
    if text:
        ax.text(x, y - size * 0.02, letter, fontsize=fs, color=INK, ha="center", va="center", zorder=4,
                fontweight="bold" if strong else "normal")


def chain(ax, x, y, letters, size=3.0, pitch=3.6, link=True, **kw):
    """A row of sites starting at x (centre of the first); returns the centres."""
    xs = [x + i * pitch for i in range(len(letters))]
    if link:
        ax.plot([xs[0], xs[-1]], [y, y], color=LINE, linewidth=0.7, zorder=1)
    for xi, c in zip(xs, letters):
        tile(ax, xi, y, c, size=size, **kw)
    return xs


def bracket(ax, x0, x1, y, text, depth=1.0, fs=5.5, color=INK2, below=True):
    """Bracket under (or over) a stretch of sites with a label."""
    s = -1 if below else 1
    ax.plot([x0, x0, x1, x1], [y, y + s * depth, y + s * depth, y], color=color, linewidth=0.6, zorder=2,
            solid_joinstyle="miter")
    ax.text((x0 + x1) / 2, y + s * (depth + 0.7), text, fontsize=fs, color=color, ha="center",
            va="top" if below else "bottom", linespacing=1.1)


def same_pairs(seq):
    """Another order of the sequence with the same neighbouring pairs and the same first and last site
    (what the pair-preserving shuffle N3 draws); the sequence itself if there is none."""
    from collections import Counter
    from itertools import permutations
    key = Counter(zip(seq, seq[1:]))
    for p in sorted(set(permutations(seq[1:-1]))):
        cand = seq[0] + "".join(p) + seq[-1]
        if cand != seq and Counter(zip(cand, cand[1:])) == key:
            return cand
    return seq


def street_example(base, input_dir, city, street_id, R=3.0, pad=30.0):
    """One street drawn along the horizontal axis: its places and sites, the places of other streets
    and the streets around it. Coordinates: u along the street (m from its start), v across it."""
    import geopandas as gpd
    import shapely
    import seqlib as sq
    from s19_street_maps import first_existing, read_geo
    po = sq.load_pois(os.path.join(base, "chains", "main"), city)
    site, sites = sq.make_sites(po, R)
    po["site"] = site
    mine = po[po.street_id == street_id].copy()
    st = sites[sites.street_id == street_id].copy()
    st["letter"] = st.l1.map(letter_of)
    st["k"] = np.arange(len(st))
    mine["k"] = mine.site.map(dict(zip(st.index, st.k)))
    mine["letter"] = mine.l1.map(letter_of)
    segs = read_geo(first_existing(os.path.join(input_dir, city, f"{city}_segments_clipped.geoparquet"),
                                   os.path.join(input_dir, city, f"{city}_segments_slim.parquet")))
    if segs.crs is None:
        segs = segs.set_crs(4326)
    one = segs[segs.id == street_id]
    utm = one.estimate_utm_crs()
    line = one.to_crs(utm).geometry.iloc[0]
    L = float(mine.street_length_m.iloc[0])
    c = line.centroid
    half = L / 2 + 150
    ll = gpd.GeoSeries([shapely.box(c.x - half, c.y - half, c.x + half, c.y + half)], crs=utm).to_crs(4326).total_bounds
    near = segs.cx[ll[0]:ll[2], ll[1]:ll[3]].to_crs(utm)
    (x0, y0), (x1, y1) = line.coords[0], line.coords[-1]
    t = np.arctan2(y1 - y0, x1 - x0)
    ct, st_ = np.cos(t), np.sin(t)

    def turn(xy):
        d = np.asarray(xy, float) - [x0, y0]
        return np.column_stack([d[:, 0] * ct + d[:, 1] * st_, -d[:, 0] * st_ + d[:, 1] * ct])

    places = gpd.read_parquet(os.path.join(input_dir, city, f"{city}_place.geoparquet"), columns=["id", "geometry"])
    places = places.cx[ll[0]:ll[2], ll[1]:ll[3]].to_crs(utm)
    uv = turn(np.column_stack([places.geometry.x, places.geometry.y]))
    places = pd.DataFrame({"poi_id": places.id.values, "u": uv[:, 0], "v": uv[:, 1]})
    mine = mine.merge(places, on="poi_id", how="left")
    other = places[places.poi_id.isin(po.poi_id) & ~places.poi_id.isin(mine.poi_id)]
    main_cls = {"primary", "secondary", "tertiary", "unclassified", "residential", "living_street", "pedestrian"}
    lines = [(turn(np.asarray(g.coords)), cl in main_cls) for g, cl in zip(near.geometry, near["class"])
             if g is not None and g.geom_type == "LineString" and g.length > 0]
    foot = shapely.transform(line, turn)
    return dict(L=L, cls=one["class"].iloc[0], line=foot, places=mine, sites=st, other=other, lines=lines,
                n_places=len(mine))


def fig1(a):
    import geopandas as gpd
    import shapely
    base, out = a.base, a.out
    UN = read(base, "joints/_units_comparison.csv")
    DS = read(a.input, "download_summary.csv")
    if UN is None or DS is None:
        return
    ex = street_example(base, a.input, a.map_city, a.street) if map_inputs(base, a.input, a.map_city, places=True) else None
    H = 129.0
    fig = new_fig(H)
    fy = lambda mm: mm / H
    fx = lambda mm: mm / 180
    top = H - 8.0                                            # mm from the bottom
    mm = fig.add_axes([0, 0, 1, 1], zorder=5)                # drawing layer in millimetres
    mm.set_xlim(0, 180)
    mm.set_ylim(0, H)
    mm.patch.set_alpha(0)
    bare(mm)

    # ---------------------------------------------------------------- a: the cities
    bb = DS.bbox.map(json.loads)
    C = pd.DataFrame({"city": DS.city, "lon": bb.map(lambda b: (b[0] + b[2]) / 2), "lat": bb.map(lambda b: (b[1] + b[3]) / 2)})
    C = C.merge(UN[UN.source == "segment"][["city", "sites"]], on="city")
    C["region"] = C.city.map(region)
    proj = "+proj=eqearth +lon_0=10"
    pts = gpd.GeoSeries(gpd.points_from_xy(C.lon, C.lat), crs=4326).to_crs(proj)
    C["x"], C["y"] = pts.x.values, pts.y.values
    land = None
    if a.land and os.path.exists(a.land):
        land = gpd.read_file(a.land).to_crs(proj)
    wa, ha = 88.0, 42.0
    ax = fig.add_axes([fx(3), fy(top - ha), fx(wa), fy(ha)])
    if land is not None:
        land.plot(ax=ax, color="#ebebeb", edgecolor="none", zorder=1)
    size = lambda s: 3.0 + np.asarray(s) / 3200.0
    for g in REGIONS:
        d = C[C.region == g].sort_values("sites", ascending=False)
        ax.scatter(d.x, d.y, s=size(d.sites), facecolor=REGION_FILL[g], edgecolor=REGION_EDGE[g], linewidth=0.4,
                   zorder=3, alpha=0.95)
    x_lo, x_hi = -1.16e7, 1.36e7
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(-5.0e6, (x_hi - x_lo) * ha / wa - 5.0e6)
    ax.set_aspect("equal")
    ax.set_xlabel("")
    ax.set_ylabel("")
    bare(ax)
    # Europe, enlarged
    eu = gpd.GeoSeries([shapely.box(-11.0, 39.5, 19.0, 54.5)], crs=4326).to_crs(proj).total_bounds
    ax.add_patch(Rectangle((eu[0], eu[1]), eu[2] - eu[0], eu[3] - eu[1], facecolor="none", edgecolor=MUTED,
                           linewidth=0.5, zorder=4))
    wi = 29.0
    hi_ = wi * (eu[3] - eu[1]) / (eu[2] - eu[0])
    axi = fig.add_axes([fx(3 + wa - wi), fy(top - ha - 2.0 - hi_), fx(wi), fy(hi_)], zorder=6)
    if land is not None:
        land.plot(ax=axi, color="#ebebeb", edgecolor="none", zorder=1)
    d = C[C.region == "Europe"].sort_values("sites", ascending=False)
    axi.scatter(d.x, d.y, s=size(d.sites), facecolor=REGION_FILL["Europe"], edgecolor=REGION_EDGE["Europe"],
                linewidth=0.4, zorder=3)
    axi.set_xlim(eu[0], eu[2])
    axi.set_ylim(eu[1], eu[3])
    axi.set_aspect("equal")
    axi.set_xlabel("")
    axi.set_ylabel("")
    axi.set_xticks([])
    axi.set_yticks([])
    axi.set_facecolor(WHITE)
    for sp in axi.spines.values():
        sp.set_visible(True)
        sp.set_color(MUTED)
        sp.set_linewidth(0.5)
    axi.text(0.04, 0.95, "Europe", transform=axi.transAxes, fontsize=5, color=INK2, ha="left", va="top")
    # keys
    yk = top - ha - 3.6
    for i, g in enumerate(REGIONS):
        xk, yy = 5.0 + (i // 3) * 22.5, yk - (i % 3) * 3.5
        mm.scatter([xk], [yy], s=13, facecolor=REGION_FILL[g], edgecolor=REGION_EDGE[g], linewidth=0.4, zorder=3)
        mm.text(xk + 1.8, yy, f"{REGION_TEXT.get(g, g).replace(chr(10), ' ')} ({int((C.region == g).sum())})", fontsize=5.5,
                color=INK, ha="left", va="center")
    yk2 = yk - 12.6
    mm.text(4.0, yk2, "Sites", fontsize=5.5, color=INK2, ha="left", va="center")
    xk = 12.0
    for s_, t_ in ((10000, "10,000"), (50000, "50,000"), (200000, "200,000")):
        mm.scatter([xk], [yk2], s=size(s_), facecolor="#dcdcdc", edgecolor=MUTED, linewidth=0.4, zorder=3)
        mm.text(xk + 1.2 + np.sqrt(size(s_)) * 0.18, yk2, t_, fontsize=5.5, color=INK2, ha="left", va="center")
        xk += 14.0
    mm.text(3.0, top + 1.6, "a", fontsize=8, fontweight="bold", color=INK, ha="left", va="bottom")
    mm.text(6.4, top + 1.75, f"{len(C)} cities in six regions", fontsize=6.5, color=INK, ha="left", va="bottom")

    # ---------------------------------------------------------------- b: from a street to a chain
    xb0, wb = 97.0, 81.0
    mm.text(xb0, top + 1.6, "b", fontsize=8, fontweight="bold", color=INK, ha="left", va="bottom")
    mm.text(xb0 + 3.4, top + 1.75, "From a street to a chain of sites", fontsize=6.5, color=INK, ha="left", va="bottom")
    if ex is None:
        mm.text(xb0 + wb / 2, top - 30.0, MAP_NOTE.format(city=cname(a.map_city)), fontsize=6, color=MUTED, ha="center", va="center")
    else:
        L, P, S = ex["L"], ex["places"], ex["sites"]
        padu = 27.0
        v_lo = min(-27.0, P.v.min() - 7.0)
        v_hi = max(27.0, P.v.max() + 7.0)
        sc = wb / (L + 2 * padu)                                 # mm per metre
        hm = (v_hi - v_lo) * sc
        ax = fig.add_axes([fx(xb0), fy(top - hm), fx(wb), fy(hm)])
        for xy, main_ in ex["lines"]:
            ax.plot(xy[:, 0], xy[:, 1], color="#cfcfcf" if main_ else "#e6e6e6", linewidth=0.9 if main_ else 0.45,
                    zorder=1, solid_capstyle="round")
        width = BUFFER_M.get(ex["cls"], 50)
        buf = ex["line"].buffer(width)
        bx, by = buf.exterior.xy
        ax.plot(bx, by, color=MUTED, linewidth=0.5, linestyle=(0, (3, 2)), zorder=2)
        o = ex["other"]
        ax.scatter(o.u, o.v, s=3.2, facecolor="#cfcfcf", edgecolor="none", zorder=2)
        lx, ly = ex["line"].xy
        ax.plot(lx, ly, color=INK, linewidth=1.4, zorder=3, solid_capstyle="butt")
        xs_site = S.x.values
        for _, r in P.iterrows():
            q = ex["line"].interpolate(r.x)
            ax.plot([r.u, q.x], [r.v, q.y], color=LETTER_EDGE[r.letter], linewidth=0.45, zorder=4)
        ax.scatter(P.u, P.v, s=9, facecolor=[LETTER_FILL[c] for c in P.letter], edgecolor=[LETTER_EDGE[c] for c in P.letter],
                   linewidth=0.45, zorder=5)
        ax.set_xlim(-padu, L + padu)
        ax.set_ylim(v_lo, v_hi)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(LINE)
            sp.set_linewidth(0.5)
        far = P.loc[P.dist_m.idxmax()]
        ax.annotate(f"{far.dist_m:.0f} m away: still nearest\nto this street", (far.u, far.v), xytext=(-5, 0),
                    textcoords="offset points", fontsize=5, color=INK2, ha="right", va="center", linespacing=1.1,
                    path_effects=HALO, zorder=6)
        ax.plot([L + padu - 4 - 25, L + padu - 4], [v_lo + 4, v_lo + 4], color=INK, linewidth=1.0, zorder=6,
                solid_capstyle="butt")
        ax.text(L + padu - 4 - 12.5, v_lo + 5.5, "25 m", fontsize=5, color=INK, ha="center", va="bottom",
                path_effects=HALO, zorder=6)
        ax.legend(handles=[Line2D([], [], marker="o", linestyle="", markerfacecolor=WHITE, markeredgecolor=INK2,
                                  markeredgewidth=0.5, markersize=3.0, label="place on this street (colour: function)"),
                           Line2D([], [], marker="o", linestyle="", markerfacecolor="#cfcfcf", markeredgecolor="none",
                                  markersize=2.4, label="place nearer to another street"),
                           Line2D([], [], color=MUTED, linewidth=0.5, linestyle=(0, (3, 2)),
                                  label=f"buffer of this street ({width} m)")],
                  loc="upper left", fontsize=5, handletextpad=0.4, borderaxespad=0.4, labelspacing=0.25, frameon=True,
                  facecolor=WHITE, edgecolor="none", framealpha=0.85, handlelength=1.4)

        # position along the street, then the chain in order
        yr = top - hm - 4.0
        xr = lambda u: xb0 + (u + padu) * sc
        mm.plot([xr(0), xr(L)], [yr, yr], color=INK, linewidth=0.8, zorder=2, solid_capstyle="butt")
        for u, t_, ha_ in ((0, "junction\n0 m", "right"), (L, f"junction\n{L:.0f} m", "left")):
            mm.plot([xr(u), xr(u)], [yr - 1.0, yr + 1.0], color=INK, linewidth=0.8, zorder=2)
            mm.text(xr(u) + (-1.2 if ha_ == "right" else 1.2), yr, t_, fontsize=5, color=INK2, ha=ha_, va="center",
                    linespacing=1.1)
        n = len(S)
        sq_, pitch = 3.5, min(4.9, (wb - 4.0) / n)
        x_first = xb0 + wb / 2 - (n - 1) * pitch / 2
        ys = yr - 8.5
        xc = [x_first + i * pitch for i in range(n)]
        for i, (u, c) in enumerate(zip(xs_site, S.letter)):
            mm.plot([xr(u), xr(u)], [yr - 0.9, yr + 0.9], color=LETTER_EDGE[c], linewidth=0.7, zorder=3)
            mm.plot([xr(u), xc[i]], [yr - 0.9, ys + sq_ / 2], color=MID, linewidth=0.4, zorder=1)
        s = "".join(S.letter)
        l1 = S.l1.values
        # what the chain shows: a run, an interleaved seam, a site that joins two functions, a single insert
        marks, used = [], set()
        runs = [(i, j) for i in range(n) for j in range(i + 2, n) if len(set(s[i:j + 1])) == 1
                and (i == 0 or s[i - 1] != s[i]) and (j == n - 1 or s[j + 1] != s[i])]
        if runs:
            marks.append((runs[0][0], runs[0][1], "run of\nlike sites"))
        alt = [i for i in range(n - 3) if s[i] == s[i + 2] and s[i + 1] == s[i + 3] and s[i] != s[i + 1]]
        if alt:
            marks.append((alt[0], alt[0] + 3, "interleaved\nseam"))
        for i0, i1, _ in marks:
            used.update(range(i0, i1 + 1))
        join = [i for i in range(1, n - 1) if l1[i - 1] != l1[i + 1] and l1[i] != l1[i - 1] and l1[i] != l1[i + 1]
                and i not in used and s[i] in "PC"]
        ins = [i for i in range(1, n - 1) if s[i - 1] == s[i + 1] != s[i] and not {i - 1, i, i + 1} & used
               and i not in join[:1]]
        mm.plot([xc[0], xc[-1]], [ys, ys], color=LINE, linewidth=0.7, zorder=1)
        for i, c in enumerate(S.letter):
            tile(mm, xc[i], ys, c, size=sq_, fs=6, strong=bool(join) and i == join[0])
        npl = S.n_pois.values
        for i in np.flatnonzero(npl > 1):
            mm.text(xc[i] + sq_ / 2 - 0.1, ys + sq_ / 2 + 0.1, f"{npl[i]}", fontsize=5, color=INK2, ha="left", va="bottom")
        yb_ = ys - sq_ / 2 - 1.3
        for i0, i1, text in marks:
            bracket(mm, xc[i0] - sq_ / 2, xc[i1] + sq_ / 2, yb_, text, fs=5)
        if join:
            j = join[0]
            mm.plot([xc[j], xc[j]], [yb_ + 0.4, yb_ - 1.0], color=INK2, linewidth=0.6, zorder=2)
            mm.text(xc[j], yb_ - 1.7, "joins two\nfunctions", fontsize=5, color=INK2, ha="center", va="top", linespacing=1.1)
        if ins:
            bracket(mm, xc[ins[0] - 1] - sq_ / 2, xc[ins[0] + 1] + sq_ / 2, yb_, "single\ninsert", fs=5)
        mm.text(xb0 + wb, yb_ - 7.6, f"small numbers: places within {R_SITE:g} m, merged into one site "
                f"({ex['n_places']} places, {n} sites)", fontsize=5, color=MUTED, ha="right", va="top")

    # ---------------------------------------------------------------- c: three null models
    yc = top - 72.0
    mm.text(3.0, yc + 1.6, "c", fontsize=8, fontweight="bold", color=INK, ha="left", va="bottom")
    mm.text(6.4, yc + 1.75, "Three shuffles, each keeping more of the street", fontsize=6.5, color=INK, ha="left", va="bottom")
    toy = ["FFSFSSB", "CPCCBPB", "SSFSFFP"]
    rng = np.random.default_rng(7)
    pool = np.array(list("".join(toy)))
    n1 = rng.permutation(pool)
    cuts = np.cumsum([0] + [len(t) for t in toy])
    worlds = [("N1", "shuffled across the city", ["".join(n1[cuts[i]:cuts[i + 1]]) for i in range(len(toy))],
               "keeps how common\neach function is"),
              ("N2", "shuffled within each street", ["".join(rng.permutation(list(t))) for t in toy],
               "keeps what each\nstreet contains"),
              ("N3", "shuffled, pairs kept", [same_pairs(t) for t in toy], "keeps every pair\nof neighbours"),
              ("Observed", "", toy, "")]
    sz, pt = 2.5, 2.95
    colw = 25.6
    xcol = [4.5 + k * colw for k in range(4)]
    for k, (name, sub, streets, keeps) in enumerate(worlds):
        x_ = xcol[k]
        mm.text(x_ - sz / 2, yc - 3.4, name, fontsize=6, fontweight="bold", color=INK, ha="left", va="center")
        mm.text(x_ - sz / 2, yc - 6.2, sub or "order along each street", fontsize=5, color=INK2, ha="left", va="center")
        for j, t in enumerate(streets):
            chain(mm, x_, yc - 10.6 - j * 3.9, list(t), size=sz, pitch=pt, text=True, fs=5, lw=0.4)
        if keeps:
            mm.text(x_ - sz / 2, yc - 21.2, keeps, fontsize=5, color=INK2, ha="left", va="top", linespacing=1.15)
    # the comparisons
    xm_ = [x + 3 * pt for x in xcol]                         # centre of each block

    def compare(x0, x1, y, text):
        mm.plot([x0, x0, x1, x1], [y + 1.2, y, y, y + 1.2], color=INK, linewidth=0.7, zorder=2, solid_joinstyle="miter")
        mm.text((x0 + x1) / 2, y - 0.9, text, fontsize=5.5, color=INK, ha="center", va="top")

    ya = yc - 29.5
    compare(xm_[0], xm_[1] - 0.8, ya, "sharing a street:  E2 / E1")
    compare(xm_[1] + 0.8, xm_[3] - 0.8, ya, "standing next door:  O / E2")
    compare(xm_[2], xm_[3] + 0.8, ya - 6.2, "beyond pairs:  O / E3")
    mm.text(xcol[0] - sz / 2, ya - 6.6, "ln(O / E1)  =  ln(E2 / E1)  +  ln(O / E2)", fontsize=6, color=INK, ha="left",
            va="center")
    mm.text(xcol[0] - sz / 2, ya - 10.0, "O, observed; E1, E2, E3, expected under N1, N2, N3", fontsize=5, color=MUTED,
            ha="left", va="center")

    # ---------------------------------------------------------------- d: how seams are measured
    xd = 113.0
    mm.text(xd, yc + 1.6, "d", fontsize=8, fontweight="bold", color=INK, ha="left", va="bottom")
    mm.text(xd + 3.4, yc + 1.75, "How seams are measured", fontsize=6.5, color=INK, ha="left", va="bottom")
    rows = [("FFSS", "hand-over  A-A-B-B", None), ("FSFS", "alternation  A-B-A-B: an interleaved seam", None),
            ("FPF", "single insert  A-x-A", 1), ("FPS", "the middle site joins two functions", 1),
            ("SSS", "run of like sites", None)]
    sz, pt = 3.0, 3.55
    for j, (t, text, strong) in enumerate(rows):
        y_ = yc - 4.6 - j * 5.0
        xs_ = [xd + 1.5 + i * pt for i in range(len(t))]
        mm.plot([xs_[0], xs_[-1]], [y_, y_], color=LINE, linewidth=0.7, zorder=1)
        for i, (xi, c) in enumerate(zip(xs_, t)):
            tile(mm, xi, y_, c, size=sz, fs=5.5, strong=(strong == i))
        mm.text(xd + 1.5 + 4 * pt + 0.5, y_, text, fontsize=5.5, color=INK, ha="left", va="center")
    yl = yc - 4.6 - len(rows) * 5.0 - 2.6
    mm.plot([xd, 177.0], [yl + 2.9, yl + 2.9], color=GRID, linewidth=0.6)
    for i, c in enumerate(LETTERS):
        x_, y_ = xd + 1.5 + (i % 2) * 33.0, yl - (i // 2) * 4.3
        tile(mm, x_, y_, c, size=sz, fs=5.5)
        mm.text(x_ + 2.6, y_, LETTER_TEXT[c], fontsize=5.5, color=INK, ha="left", va="center")
    save(fig, out, "fig1_reading_streets")


def city_summaries(base):
    """summary.json of the first-stage analysis, one row per study city."""
    F = read(base, "dialects/_features.csv")
    study = set(F.city) if F is not None else None
    rows = []
    for p in sorted(glob.glob(os.path.join(base, "analysis", "main", "*", "summary.json"))):
        d = json.load(open(p, encoding="utf-8"))
        if study is None or d.get("city") in study:
            rows.append(d)
    S = pd.DataFrame(rows)
    S["group"] = S.city.map(region)
    return S.reset_index(drop=True)


def city_lines(ax, D, x, y, norm=None, color=SKY, median_color=BLUE_D, label="median city", lw=0.45):
    """One thin line per city and the median across cities at each x."""
    for _, d in D.groupby("_city"):
        ax.plot(d[x], d[y], color=color, linewidth=lw, alpha=0.75, zorder=2)
    m = D.groupby(x)[y].median()
    n = D.groupby(x)[y].size()
    m = m[n >= 0.5 * D._city.nunique()]
    ax.plot(m.index, m.values, color=median_color, linewidth=1.3, zorder=4, label=label)
    return m


def figS1(a):
    base, out = a.base, a.out
    Hs = per_city(base, "analysis/main/*/e1a_segment_length_hist.csv")
    Hn = per_city(base, "analysis/main/*/e1a_npoi_hist.csv")
    Hd = per_city(base, "analysis/main/*/e1a_npoi_by_length_decile.csv")
    S = city_summaries(base)
    if any(x is None for x in (Hs, Hn, Hd)) or not len(S):
        return
    keep = set(S.city)
    Hs, Hn, Hd = (d[d._city.isin(keep)].copy() for d in (Hs, Hn, Hd))
    fig = new_fig(60)
    gs = fig.add_gridspec(1, 4, left=0.062, right=0.985, top=0.87, bottom=0.2, wspace=0.42, width_ratios=[1, 1, 1, 1.15])
    # a: segment lengths
    ax = fig.add_subplot(gs[0, 0])
    Hs["x"] = np.sqrt(Hs.bin_left_m * Hs.bin_right_m).round(3)
    Hs["share"] = 100 * Hs["count"] / Hs.groupby("_city")["count"].transform("sum")
    city_lines(ax, Hs, "x", "share")
    ax.set_xscale("log")
    ax.set_xlim(1, 3000)
    ax.set_ylim(0, None)
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_xlabel("Segment length (m, log scale)")
    ax.set_ylabel("Share of segments (%)")
    style(ax, grid="both")
    ax.text(0.04, 0.95, f"median segment\n{S.seglen_median_m.median():.0f} m (median city)", transform=ax.transAxes, fontsize=5.5,
            color=INK, ha="left", va="top", linespacing=1.2)
    panel(ax, "a", "Segment lengths", dx=-pts_mm(9.5))
    # b: places per segment
    ax = fig.add_subplot(gs[0, 1])
    Hn = Hn[Hn.n_poi >= 1].copy()
    Hn["share"] = 100 * Hn["count"] / Hn.groupby("_city")["count"].transform("sum")
    city_lines(ax, Hn[Hn.n_poi <= 100], "n_poi", "share")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 100)
    ax.set_ylim(0.003, 100)
    ax.set_xticks([1, 10, 100], ["1", "10", "100"])
    ax.set_yticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    ax.set_xlabel("Places on a segment (log scale)")
    ax.set_ylabel("Share of segments with places\n(%, log scale)")
    style(ax, grid="both")
    ax.text(0.96, 0.95, f"three or more places:\n{100 * S.share_nonempty_n_ge3.median():.0f}% of these segments", transform=ax.transAxes,
            fontsize=5.5, color=INK, ha="right", va="top", linespacing=1.2)
    panel(ax, "b", "Places per segment", dx=-pts_mm(11.5))
    # c: places by length decile
    ax = fig.add_subplot(gs[0, 2])
    Hd["decile"] = Hd.groupby("_city").cumcount() + 1
    city_lines(ax, Hd, "decile", "mean")
    ax.set_yscale("log")
    ax.set_yticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
    ax.set_xticks([1, 4, 7, 10])
    ax.set_xlabel("Decile of segment length\n(1 shortest, 10 longest)")
    ax.set_ylabel("Mean number of places\n(log scale)")
    style(ax, grid="both")
    panel(ax, "c", "Places by length", dx=-pts_mm(10.5))
    ax.legend(handles=[Line2D([], [], color=SKY, linewidth=0.6, label="single cities"),
                       Line2D([], [], color=BLUE_D, linewidth=1.3, label="median city")],
              loc="lower right", handlelength=1.4, borderaxespad=0.3, labelspacing=0.25)
    # d: correlation by region
    ax = fig.add_subplot(gs[0, 3])
    col = "spearman_len_npoi_nonempty"                      # segments with places
    by_region(ax, S, col, "Spearman correlation of segment\nlength with number of places", seed=11, ref=0, xlim=(-0.04, 0.56))
    ax.set_xticks([0, 0.2, 0.4])
    panel(ax, "d", f"Weak correlation (median city {S[col].median():.2f})", dx=-pts_mm(23))
    save(fig, out, "figS1_segment_lengths")


def domain_matrix(ax, G, col, rule, vmax, title_, ylabels=True):
    n = len(DOMAIN_ORDER)
    idx = {d: i for i, d in enumerate(DOMAIN_ORDER)}
    A = np.full((n, n), np.nan)
    B = {}
    for r in G.itertuples():
        if r.a in idx and r.b in idx and np.isfinite(getattr(r, col)):
            i, j = max(idx[r.a], idx[r.b]), min(idx[r.a], idx[r.b])
            A[i, j] = np.log2(getattr(r, col))
            B[(i, j)] = str(getattr(r, rule)) not in ("free", "indifferent", "nan", "None", "weak")
    mesh = ax.pcolormesh(np.ma.masked_invalid(A), cmap=DIVERGING, vmin=-vmax, vmax=vmax, edgecolors=WHITE, linewidth=0.8)
    for (i, j), b in B.items():
        v = A[i, j]
        ax.text(j + 0.5, i + 0.5, f"{2 ** v:.2f}", ha="center", va="center", fontsize=5,
                color=WHITE if abs(v) >= 0.78 * vmax else (INK if b else INK2), fontweight="bold" if b else "normal")
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    ax.set_aspect("equal")
    ax.set_anchor("NW")
    names = [DOMAIN_NAME.get(d, d.replace("_", " ")) for d in DOMAIN_ORDER]
    ax.set_xticks(np.arange(n) + 0.5, names, fontsize=5.5, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_yticks(np.arange(n) + 0.5, names if ylabels else [""] * n, fontsize=5.5)
    ax.tick_params(length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cax = ax.inset_axes([0.56, 0.86, 0.4, 0.035])
    cb = plt.colorbar(mesh, cax=cax, orientation="horizontal", ticks=[-vmax, 0, vmax])
    cb.outline.set_visible(False)
    cb.ax.set_xticklabels([f"{2 ** -vmax:.2f}", "1", f"{2 ** vmax:.2f}"])
    cb.ax.tick_params(labelsize=5, length=0, colors=INK2, pad=1.5)
    cax.set_title(title_, fontsize=5.5, color=INK2, loc="left", pad=2.5)


def figS2(a):
    G = read(a.base, "grammar/R3/_grammar_l1.csv")
    if G is None:
        return
    H = 104.0
    fig = new_fig(H)
    w = 71.0
    ax = fig.add_axes([36 / 180, 1 - (8 + w) / H, w / 180, w / H])
    domain_matrix(ax, G, "med_ord", "order_rule", np.log2(1.25), "O / E2 (median city)")
    panel(ax, "a", "Standing next door", dx=-pts_mm(33))
    ax = fig.add_axes([108 / 180, 1 - (8 + w) / H, w / 180, w / H])
    domain_matrix(ax, G, "med_str", "street_rule", np.log2(3.0), "E2 / E1 (median city)", ylabels=False)
    panel(ax, "b", "Sharing a street", dx=-pts_mm(1))
    fig.text(36 / 180, 3.0 / H, "Bold: the departure is a rule (sign test across cities, P < 0.01, median effect of at least 5%). "
             "Diagonal: like with like.", fontsize=5.5, color=INK2, ha="left", va="bottom")
    save(fig, a.out, "figS2_domain_pairs")


def figS5(a):
    D = read(a.checks, "D_join_prob.csv")
    if D is None:
        return
    d = D[D["size"] >= 100].copy()
    n = d.groupby("city").size()
    d = d[d.city.isin(n[n >= 10].index)]
    r = pd.Series({c: g["mean"].corr(g["pred"]) for c, g in d.groupby("city")}, name="r").rename_axis("city").reset_index()
    r["group"] = r.city.map(region)
    fig = new_fig(60)
    show = [c for c in ("london", "tokyo", "new_york", "sao_paulo", "cairo", "bangalore") if c in set(d.city)][:5]
    x0, wp, gp = 14.0, 21.5, 3.6
    for k, c in enumerate(show):
        ax = fig.add_axes([(x0 + k * (wp + gp)) / 180, 0.26, wp / 180, 0.52])
        g = d[d.city == c]
        lo, hi = 0.55, 0.92
        ax.plot([lo, hi], [lo, hi], color=LINE, linewidth=0.7, zorder=1)
        ax.scatter(g.pred, g["mean"], s=5, facecolor=SKY, edgecolor=BLUE, linewidth=0.3, zorder=2)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo - 0.05, hi)
        ax.set_xticks([0.6, 0.8])
        ax.set_yticks([0.6, 0.8])
        if k:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Observed share of sites that\njoin two different functions")
            panel(ax, "a", "Within single cities", dx=-pts_mm(11), dy=13)
        if k == 2:
            ax.set_xlabel("Neighbour diversity, J (equation 5); one point per category with at least 100 interior sites")
        ax.set_title(cname(c), fontsize=5.5, color=INK, pad=2.5)
        ax.text(0.95, 0.06, f"r = {g['mean'].corr(g['pred']):.2f}\n{len(g)} categories", transform=ax.transAxes, fontsize=5,
                color=INK, ha="right", va="bottom", linespacing=1.2)
        style(ax, grid="both")
    ax = fig.add_axes([153 / 180, 0.26, 24 / 180, 0.52])
    by_region(ax, r, "r", "Pearson correlation\nwithin a city", seed=5, xlim=(0.4, 1.17), labels=False)
    for i, g in enumerate(REGIONS):
        ax.text(-0.04, i, f"{REGION_TEXT.get(g, g)}", transform=ax.get_yaxis_transform(), fontsize=5, color=INK2, ha="right",
                va="center", linespacing=1.0)
    ax.set_xticks([0.5, 0.75, 1.0], ["0.5", "0.75", "1"])
    panel(ax, "b", f"{len(r)} cities, median {r.r.median():.2f}", dx=-pts_mm(21), dy=13)
    save(fig, a.out, "figS5_neighbour_diversity")


NET_CENTRALITY = [("strength", "strength"), ("betweenness_binary", "betweenness (binary)"), ("eigenvector", "eigenvector"),
                  ("betweenness", "betweenness (weighted)")]
NET_RELIABILITY = [("sites", "number of sites", "raw"), ("betweenness_binary", "raw betweenness (binary)", "raw"),
                   ("eigenvector", "raw eigenvector", "raw"), ("betweenness", "raw betweenness (weighted)", "raw"),
                   ("betweenness_corrected", "corrected betweenness", "raw"),
                   ("P_domain", "participation (domains)", "corrected"), ("L_domain", "linker score (domains)", "corrected"),
                   ("L_street", "linker score (street modules)", "corrected"),
                   ("L_order", "linker score (order modules)", "corrected"), ("mean_w", "mean corrected weight", "corrected")]
NET_COLS = [("sites", "number\nof sites"), ("betweenness_binary", "raw\nbetweenness"), ("eigenvector", "raw\neigenvector"),
            ("betweenness_corrected", "corrected\nbetweenness"), ("L_domain", "linker score\n(domains)"),
            ("L_street", "linker score\n(street)"), ("L_order", "linker score\n(order)"), ("mean_w", "mean\nweight")]


def figS7(a):
    base = a.base
    C = read(base, "networks/R3/_cities.csv")
    R = read(base, "networks/R3/_reliability.csv")
    G = read(base, "networks/R3/_groups.csv")
    if any(x is None for x in (C, R, G)):
        return
    C["group"] = C.city.map(region)
    H = 126.0
    fig = new_fig(H)
    fx, fy = (lambda v: v / 180), (lambda v: v / H)
    top = H - 9.0
    # a: what a raw edge weight measures
    h1 = 30.0
    ax = fig.add_axes([fx(30), fy(top - 6 - h1), fx(38), fy(h1)])
    rows = [("All cities", C)] + [(REGION_TEXT.get(g, g).replace("\n", " "), C[C.group == g]) for g in REGIONS]
    parts_ = [("how common the categories are", "#8c8c8c"), ("sharing streets", SKY), ("order along the street", BLUE)]
    for i, (name, d) in enumerate(rows):
        f = 100 * d.share_frequency.clip(lower=0).median()
        fa = 100 * d.share_frequency_aggregation.median()
        left = 0.0
        for (lbl, col), v in zip(parts_, (f, fa - f, 100 - fa)):
            ax.barh(i, v, left=left, height=0.64, color=col, edgecolor=WHITE, linewidth=0.6, label=lbl if i == 0 else None)
            if i == 0 and v >= 12:
                ax.text(left + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=5.5, color=WHITE if col != SKY else INK)
            elif i == 0:
                ax.text(101.5, i, f"{v:.0f}%", ha="left", va="center", fontsize=5.5, color=BLUE_D)
            left += v
    ax.set_yticks(range(len(rows)), [n for n, _ in rows])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Variance of raw edge weights explained\n(%, median city)")
    style(ax)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.72, 1.0), ncol=3, handlelength=0.9, columnspacing=0.8, borderaxespad=0.2,
              handletextpad=0.4)
    panel_at(fig, fx(3), fy(top + 2.0), "a", "A raw edge weight mostly reflects how common two categories are")
    # b: raw centrality against category size and shuffled cities
    ax = fig.add_axes([fx(112), fy(top - 6 - h1), fx(62), fy(h1)])
    comps = [("sites", "number of sites", "#8c8c8c", "o"), ("N1", "city shuffled (N1)", SKY, "o"),
             ("N2", "shuffled within streets (N2)", BLUE, "o"), ("N2_vs_N2", "two N2 copies (ceiling)", BLUE_D, "D")]
    for i, (m, name) in enumerate(NET_CENTRALITY):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color=GREY, linewidth=0, zorder=0)
        for k, (suf, cn, col, mk) in enumerate(comps):
            cn_ = f"rho_{m}_{suf}"
            if cn_ not in C:
                continue
            v = C[cn_].dropna().values
            yy = i + (k - 1.5) * 0.19
            ax.scatter(v, np.full(len(v), yy), s=3, color=col, alpha=0.35, linewidth=0, zorder=2)
            ax.scatter([np.median(v)], [yy], s=15, marker=mk, facecolor=WHITE if mk == "D" else col, edgecolor=INK2 if mk == "o"
                       else col, linewidth=0.6, zorder=3)
    ax.set_yticks(range(len(NET_CENTRALITY)), [t for _, t in NET_CENTRALITY])
    ax.set_ylim(len(NET_CENTRALITY) - 0.5, -0.5)
    ax.set_xlim(0.2, 1.02)
    ax.set_xlabel("Spearman correlation of category ranks with the raw network\n(one point per city; large marker, median)")
    style(ax, grid="x")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[Line2D([], [], marker=mk, linestyle="", markerfacecolor=WHITE if mk == "D" else col, markeredgecolor=INK2
                              if mk == "o" else col, markeredgewidth=0.6, markersize=3.6, label=cn) for _, cn, col, mk in comps],
              loc="lower left", bbox_to_anchor=(-0.42, 1.0), ncol=4, handletextpad=0.1, columnspacing=0.7, borderaxespad=0.2)
    panel_at(fig, fx(84), fy(top + 2.0), "b", "Raw centrality follows the number of sites")
    # c: reliability of category ranks
    y2 = top - 6 - h1 - 24.0
    h2 = 40.0
    ax = fig.add_axes([fx(42), fy(y2 - h2), fx(30), fy(h2)])
    Rr = R.set_index("measure")
    rws = [(m, t, k) for m, t, k in NET_RELIABILITY if m in Rr.index]
    for i, (m, t, kind) in enumerate(rws):
        r = Rr.loc[m]
        col, ec = (BLUE, BLUE_D) if kind == "raw" else (LILAC, LILAC_D)
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color=GREY, linewidth=0, zorder=0)
        ax.plot([r.rho_half_p05, r.rho_half_p95], [i, i], color=ec, linewidth=0.9, zorder=2, solid_capstyle="butt")
        ax.scatter([r.rho_half], [i], s=13, facecolor=col, edgecolor=ec, linewidth=0.5, zorder=3)
        ax.text(1.04, i, f"{r.rho_half:.2f}", transform=ax.get_yaxis_transform(), fontsize=5.5, color=INK, va="center")
    ax.set_yticks(range(len(rws)), [t for _, t, _ in rws])
    ax.set_ylim(len(rws) - 0.5, -0.5)
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1"])
    ax.set_xlabel("Spearman correlation between\ntwo random halves of the cities\n(line: 5th to 95th percentile of 200 splits)")
    style(ax, grid="x")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    panel_at(fig, fx(3), fy(y2 + 2.5), "c", "Reliability of category ranks")
    # d: groups, median within-city percentile on every measure
    Gi = G.set_index("group")
    gcols = [g for g in GROUP_KEYS + ["other labels"] if g in Gi.index]
    head = {"personal services": "personal\nservices", "small public services": "small public\nservices", "everyday commerce":
            "everyday\ncommerce", "original catalysts": "most central in\nraw networks", "other labels": "other\ncategories"}
    ax = fig.add_axes([fx(112), fy(y2 - h2 + 2.0), fx(65), fy(h2 - 6.0)])
    for i, (m, t) in enumerate(NET_COLS):
        for j, g in enumerate(gcols):
            v = Gi.loc[g, f"{m}_pct"]
            ax.add_patch(Rectangle((j + 0.03, i + 0.06), 0.94, 0.88, facecolor=DIVERGING(0.5 + (v - 0.5) / 0.9), edgecolor="none"))
            vs = Gi.loc[g, f"{m}_vs_other"] if f"{m}_vs_other" in Gi and g != "other labels" else ""
            vs = "" if (isinstance(vs, float) and np.isnan(vs)) else str(vs)
            dark = abs(v - 0.5) > 0.36
            ax.text(j + (0.3 if vs else 0.5), i + 0.5, f"{v:.2f}", ha="center", va="center", fontsize=5.5, color=WHITE if dark else INK)
            if vs:
                ax.text(j + 0.7, i + 0.5, vs, ha="center", va="center", fontsize=5, color=WHITE if dark else INK2)
    ax.set_xlim(0, len(gcols))
    ax.set_ylim(len(NET_COLS), 0)
    ax.set_xticks(np.arange(len(gcols)) + 0.5, [head[g] for g in gcols], fontsize=5.5, linespacing=1.0)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(NET_COLS)) + 0.5, [t.replace("\n", " ") for _, t in NET_COLS], fontsize=5.5)
    ax.tick_params(length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(0.0, -0.04, "Median within-city percentile; right, cities above : below the other categories", transform=ax.transAxes,
            fontsize=5, color=INK2, ha="left", va="top")
    panel_at(fig, fx(84), fy(y2 + 2.5), "d", "The four groups on every measure")
    save(fig, a.out, "figS7_networks")


def figS8(a):
    base = a.base
    P = per_city(base, "analysis/main/*/e1b_pattern_counts.csv")
    S = city_summaries(base)
    if P is None or not len(S):
        return
    P = P[P._city.isin(set(S.city))]
    M = P.groupby(["_city", "model", "L"]).F.mean().reset_index()
    ok = set(S[S.alpha_observed.notna()].city)              # cities in which the decay could be fitted
    M = M[M._city.isin(ok)].copy()
    M["rel"] = M.F / M.groupby(["_city", "model"]).F.transform("first")
    S = S[S.city.isin(ok)]
    worlds = [("shuffle_city", "shuffled across the city (N1)", RED, RED_D), ("shuffle_street", "shuffled within streets (N2)",
              LILAC, LILAC_D), ("observed", "observed", SKY, BLUE_D)]
    fig = new_fig(78)
    gs = fig.add_gridspec(1, 4, left=0.065, right=0.985, top=0.9, bottom=0.31, wspace=0.5, width_ratios=[1.15, 1.15, 0.9, 0.9])
    L = np.arange(3, 11)
    med = {}
    for k, logx in enumerate((True, False)):
        ax = fig.add_subplot(gs[0, k])
        for model, name, c, cd in worlds:
            d = M[(M.model == model) & (M.F > 0)]
            if model == "observed":
                for _, g in d.groupby("_city"):
                    ax.plot(g.L, g.rel, color=c, linewidth=0.4, alpha=0.7, zorder=2)
            m = M[M.model == model].groupby("L").rel.median().reindex(L)
            m = m[m > 0]
            med[model] = m
            ax.plot(m.index, m.values, color=cd, linewidth=1.2, marker="o", markersize=2.6, markerfacecolor=c if model != "observed"
                    else BLUE, markeredgecolor=cd, markeredgewidth=0.5, zorder=4, label=f"{name}, median city")
        y = np.log(med["observed"].reindex(L).values)
        if logx:
            b, a0 = np.polyfit(np.log(L), y, 1)
            ax.plot(L, np.exp(a0 + b * np.log(L)), color=INK, linewidth=0.7, linestyle=(0, (3, 2)), zorder=5,
                    label="power law fitted to the observed median")
            ax.set_xscale("log")
            ax.set_xticks([3, 4, 5, 6, 8, 10], ["3", "4", "5", "6", "8", "10"])
            ax.minorticks_off()
            ax.set_xlabel("Length of the pattern (places, log scale)")
            ax.set_ylabel("Frequency relative to length 3\n(log scale)")
            panel(ax, "a", "Log–log axes", dx=-pts_mm(11.5))
        else:
            b, a0 = np.polyfit(L, y, 1)
            ax.plot(L, np.exp(a0 + b * L), color=INK, linewidth=0.7, linestyle=(0, (1, 1.5)), zorder=5,
                    label="exponential fitted to the observed median")
            ax.set_xticks([3, 4, 5, 6, 7, 8, 9, 10])
            ax.set_xlabel("Length of the pattern (places)")
            panel(ax, "b", "Log–linear axes", dx=-pts_mm(9))
        ax.set_yscale("log")
        ax.set_ylim(3e-7, 2.0)
        style(ax, grid="both")
        if k == 0:
            h_, l_ = ax.get_legend_handles_labels()
            h_.insert(3, Line2D([], [], color=SKY, linewidth=0.6))
            l_.insert(3, f"observed, single cities ({len(ok)})")
        else:
            h2_, l2_ = ax.get_legend_handles_labels()
            h_.append(h2_[-1])
            l_.append(l2_[-1])
    fig.legend(h_, l_, loc="lower left", bbox_to_anchor=(0.062, 0.03), ncol=3, columnspacing=1.2, handlelength=1.8,
               borderaxespad=0, labelspacing=0.3)
    # c: fitted exponents
    ax = fig.add_subplot(gs[0, 2])
    cols = [("alpha_shuffle_city_mean", "N1", RED, RED_D), ("alpha_shuffle_street_mean", "N2", LILAC, LILAC_D),
            ("alpha_observed", "observed", SKY, BLUE_D)]
    for i, (col, name, c, cd) in enumerate(cols):
        v = S[col].dropna().values
        ax.scatter(i + jitter(len(v), 0.2, 3 + i), v, s=6, facecolor=c, edgecolor=cd, linewidth=0.3, zorder=2)
        ax.plot([i - 0.32, i + 0.32], [np.median(v)] * 2, color=INK, linewidth=1.1, zorder=3)
        ax.text(i, np.median(v) + 0.45, f"{np.median(v):.1f}", fontsize=5.5, color=INK, ha="center", va="bottom", path_effects=HALO,
                zorder=4)
    ax.set_xticks(range(3), [n for _, n, _, _ in cols])
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylabel("Fitted exponent α (steeper decay upwards)")
    style(ax, grid="y")
    panel(ax, "c", "Shuffles decay faster", dx=-pts_mm(9.5))
    # d: which form fits
    ax = fig.add_subplot(gs[0, 3])
    v = S.aic_powerlaw_minus_exp.dropna().values
    col = np.where(v < 0, BLUE, RED)
    ax.scatter(jitter(len(v), 0.25, 9), v, s=7, c=list(col), edgecolors=[BLUE_D if x < 0 else RED_D for x in v], linewidths=0.3,
               zorder=2)
    refline(ax, y=0)
    ax.set_xlim(-0.7, 0.7)
    ax.set_ylim(-50, 44)
    ax.set_xticks([])
    ax.set_ylabel("AIC of the power law minus AIC of the exponential")
    ax.text(0.5, 0.97, f"exponential fits better: {(v > 0).sum()} cities", transform=ax.transAxes, fontsize=5.5, color=RED_D,
            ha="center", va="top")
    ax.text(0.5, 0.03, f"power law fits better: {(v < 0).sum()} cities", transform=ax.transAxes, fontsize=5.5, color=BLUE_D,
            ha="center", va="bottom")
    style(ax, grid="y")
    ax.spines["bottom"].set_visible(False)
    panel(ax, "d", "Neither form is favoured", dx=-pts_mm(9.5))
    save(fig, a.out, "figS8_pattern_fits")


SI_MAP_CITIES = ["cairo", "london", "new_york", "sao_paulo", "tokyo"]


def si_layers(a, side_km):
    """Map layers of the five cities (cached within one run)."""
    MS = read(a.base, "maps_R3/street_map_stats.csv")
    cache = getattr(a, "_si_layers", {})
    if MS is None:
        return {}
    for c in SI_MAP_CITIES:
        if c in cache or not map_inputs(a.base, a.input, c):
            continue
        st = MS[MS.city == c].iloc[0]
        cx, cy = st.window_x0 + st.window_km * 500, st.window_y0 + st.window_km * 500
        half = side_km * 500
        cache[c] = (city_layers(a.base, a.input, c, window=(cx - half, cy - half, cx + half, cy + half), repeats=(3, 6, 10)),
                    (cx, cy))
        print("   layers", c, flush=True)
    a._si_layers = cache
    return cache


def figS9(a):
    side = 3.0
    lay = si_layers(a, 8.0)
    MS = read(a.base, "maps_R3/street_map_stats.csv")
    if not lay or MS is None:
        return
    cities = [c for c in SI_MAP_CITIES if c in lay]
    wm, gap = 33.2, 1.6
    H = 9 + 3 * (wm + 5.0) + 11
    fig = new_fig(H)
    worlds = [("observed", "Observed", "share_run_obs"), ("N2", "Shuffled within each street (N2)", "share_run_N2"),
              ("N1", "Shuffled across the city (N1)", "share_run_N1")]
    for i, (w, wname, col) in enumerate(worlds):
        y = H - 9 - (i + 1) * (wm + 5.0) + 5.0 + 0.0
        fig.text(3.5 / 180, (y + wm + 1.2) / H, wname, fontsize=6.5, color=INK, ha="left", va="bottom", fontweight="bold")
        for k, c in enumerate(cities):
            L, (cx, cy) = lay[c]
            win = (cx - side * 500, cy - side * 500, cx + side * 500, cy + side * 500)
            ax = fig.add_axes([(3.5 + k * (wm + gap)) / 180, y / H, wm / 180, wm / H])
            draw_run_map(ax, L, w, win, lw=(0.2, 0.45, 1.0), scalebar=1000 if (i == 0 and k == 0) else 0, raster=True)
            st = MS[MS.city == c].iloc[0]
            ax.text(0.03, 0.97, f"{cname(c)}" if i == 0 else "", transform=ax.transAxes, fontsize=6, color=INK, ha="left", va="top",
                    path_effects=HALO, zorder=7)
            ax.text(0.03, 0.03, f"{100 * st[col]:.1f}% of streets", transform=ax.transAxes, fontsize=5.5, color=BLUE_D, ha="left",
                    va="bottom", path_effects=HALO, zorder=7, fontweight="bold")
    fig.legend(handles=[Line2D([], [], color=BLUE_D, linewidth=1.4, label="run of at least three sites of the same category"),
                        Line2D([], [], color="#bdbdbd", linewidth=0.8, label="street with at least three sites"),
                        Line2D([], [], color="#e0e0e0", linewidth=0.5, label="other streets")],
               loc="lower left", bbox_to_anchor=(3.5 / 180, 5.6 / H), ncol=3, columnspacing=1.6, handlelength=1.8, borderaxespad=0)
    fig.text(3.5 / 180, 1.8 / H, f"{side:g} × {side:g} km at the centre of each city; shares: all streets with at least three "
             "sites, mean of 50 shuffles", fontsize=5.5, color=INK2, ha="left", va="bottom")
    save(fig, a.out, "figS9_run_maps", dpi_pdf=500)


def figS10(a):
    side = 8.0
    lay = si_layers(a, side)
    RS = read(a.base, "repeat_maps_R3/repeat_stats.csv")
    if not lay or RS is None:
        return
    import geopandas as gpd
    cities = [c for c in SI_MAP_CITIES if c in lay]
    wm, gap = 33.2, 1.6
    H = 9 + 3 * (wm + 5.0) + 11
    fig = new_fig(H)
    for i, Ln in enumerate((3, 6, 10)):
        y = H - 9 - (i + 1) * (wm + 5.0) + 5.0 + 0.0
        fig.text(3.5 / 180, (y + wm + 1.2) / H, f"Sequences of {Ln} sites that recur on another street", fontsize=6.5, color=INK,
                 ha="left", va="bottom", fontweight="bold")
        for k, c in enumerate(cities):
            L, (cx, cy) = lay[c]
            win = (cx - side * 500, cy - side * 500, cx + side * 500, cy + side * 500)
            ax = fig.add_axes([(3.5 + k * (wm + gap)) / 180, y / H, wm / 180, wm / H])
            hi = L["segs"][L["segs"].id.isin(L["repeat"][Ln])]
            draw_run_map(ax, L, None, win, lw=(0.12, 0.25, 0.7 if Ln > 3 else 0.35), scalebar=2000 if (i == 0 and k == 0) else 0,
                         raster=True, hi=hi, ge=Ln)
            st = RS[(RS.city == c) & (RS.L == Ln)].iloc[0]
            ax.text(0.03, 0.97, f"{cname(c)}" if i == 0 else "", transform=ax.transAxes, fontsize=6, color=INK, ha="left", va="top",
                    path_effects=HALO, zorder=7)
            ax.text(0.03, 0.03, f"{int(st.streets_repeat):,} streets\nN2 {st.streets_repeat_N2:,.0f}   N1 {st.streets_repeat_N1:,.0f}",
                    transform=ax.transAxes, fontsize=5.5, color=INK, ha="left", va="bottom", path_effects=HALO, zorder=7,
                    linespacing=1.15)
    fig.legend(handles=[Line2D([], [], color=BLUE_D, linewidth=1.4, label="street holding a recurring sequence"),
                        Line2D([], [], color="#bdbdbd", linewidth=0.8, label="street with enough sites for the sequence"),
                        Line2D([], [], color="#e0e0e0", linewidth=0.5, label="other streets")],
               loc="lower left", bbox_to_anchor=(3.5 / 180, 5.6 / H), ncol=3, columnspacing=1.6, handlelength=1.8, borderaxespad=0)
    fig.text(3.5 / 180, 1.8 / H, f"{side:g} × {side:g} km; counts: whole city, observed and mean of five shuffles (N2, N1)",
             fontsize=5.5, color=INK2, ha="left", va="bottom")
    save(fig, a.out, "figS10_recurring_sequences", dpi_pdf=500)


def figS3(a):
    """Like functions next door in detail: by region, by the distance between places, over a few doors."""
    base = a.base
    D = read(base, "dialects/_features.csv")
    S = read(base, "sequence/main/R3/_summary_all.csv")
    L = per_city(base, "local_diversity/R3/*/local_diversity.csv")
    if any(x is None for x in (D, S, L)):
        return
    r1, r2, g1 = 44.0, 50.0, 24.0
    H = 10 + r1 + g1 + r2 + 12
    fig = new_fig(H)
    fy = lambda mm: mm / H
    fx = lambda mm: mm / 180
    top = 1 - fy(10)
    K = D[D.kept].copy()
    K["info_pct"] = K.info_order * 100
    specs = [("like_order", "Like functions next door,\nO / N2", "{:.2f}", 1, (0.97, 1.42), [1.0, 1.1, 1.2, 1.3],
              "Like functions next door"),
             ("info_pct", "Share of the information between\nneighbouring sites that lies in order, φ (%)", "{:.0f}%",
              None, (0, 62), [0, 20, 40, 60], "Order share of neighbour information"),
             ("theme_block", "Theme in one block,\nobserved / N2", "{:.2f}", 1, (0.5, 2.9), [0.5, 1, 1.5, 2, 2.5],
              "Themes form one block")]
    xs = [27.0, 82.0, 137.0]
    for k, (col, xl, fmt, ref, lim, ticks, title_) in enumerate(specs):
        ax = fig.add_axes([fx(xs[k]), top - fy(r1), fx(41), fy(r1)])
        by_region(ax, K, col, xl, seed=31 + 6 * k, fmt=fmt, ref=ref, xlim=lim, labels=(k == 0))
        ax.set_xticks(ticks)
        if col == "info_pct":
            m = K[col].median()
            ax.axvline(m, color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
        panel_at(fig, fx(xs[k] - (24 if k == 0 else 4)), top + 5 / 72 / fig.get_figheight(), "abc"[k], title_)
    fig.text(fx(178), top - fy(r1 + 12.5), f"One point per city ({len(K)} cities); red bar and number: regional median; "
             "dashed line in b: median of all cities", fontsize=5.3, color=INK2, ha="right", va="top")
    y2 = top - fy(r1 + g1 + r2)
    S = S.copy()
    S["group"] = S.city.map(region)
    ok = S[S.l2_pairs > 2000].copy()
    ax = fig.add_axes([fx(14), y2, fx(72), fy(r2)])
    p_gap_decay(ax, ok)
    panel(ax, "d", "A preference of neighbouring doors", dx=-pts_mm(10), dy=6)
    ax = fig.add_axes([fx(106), y2, fx(72), fy(r2)])
    p_local_diversity(ax, L)
    panel(ax, "e", "Order lowers diversity over a few doors", dx=-pts_mm(11), dy=6)
    save(fig, a.out, "figS3_like_next_door")


def figS4(a):
    """Pairs of different categories: how many have a preference, and the strongest in each direction."""
    P = read(a.base, "grammar/R3/_grammar_l2_pairs.csv")
    if P is None:
        return
    wm, cnt, free, weak = pair_classes(P)
    nshow = 15
    pitch = 2.7
    hl = (nshow + 1.2) * pitch
    H = 12 + 3 + 12 + hl + 14
    fig = new_fig(H)
    fy = lambda mm: mm / H
    fx = lambda mm: mm / 180
    top = 1 - fy(12)
    axb = fig.add_axes([fx(4), top - fy(3), fx(174), fy(3)])
    p_pair_bar(axb, P, legend_anchor=(-0.002, -0.35), fs=5.5)
    panel_at(fig, fx(3), top + 12 / 72 / fig.get_figheight(), "a", "Most pairs of categories have no preference")
    short = {"performing_arts_venue": "performing arts", "building_or_construction_service": "construction service",
             "social_or_community_service": "community service", "sport_or_fitness_facility": "sport facility",
             "sport_or_recreation_club": "sport club", "technical_service": "technical service"}
    nm = lambda x: short.get(x, lab(x))
    named = wm[~wm.a.isin(DOMAIN_NAME) & ~wm.b.isin(DOMAIN_NAME)]
    att = named[named.order_rule == "together"].sort_values("med_ord", ascending=False).head(nshow)
    av = named[named.order_rule == "apart"].sort_values("med_ord").head(nshow)
    yl = top - fy(3 + 12 + hl)
    for k, (d, text, x0, lim, ticks) in enumerate(((att, f"Together: the {nshow} strongest pairs", 4.0, (0.97, 1.47), [1.0, 1.2, 1.4]),
                                                   (av, f"Apart: the {nshow} strongest pairs", 95.0, (0.76, 1.015), [0.8, 0.9, 1.0]))):
        wl, wn = 24.0, 49.0                                  # width of the axis and of the names (mm)
        ax = fig.add_axes([fx(x0 + wn), yl, fx(wl), fy(hl)])
        tr = ax.get_yaxis_transform()
        xname = -wn / wl
        for i, (_, r) in enumerate(d.iterrows()):
            c, ce = (BLUE, BLUE_D) if r.med_ord >= 1 else (RED, RED_D)
            same = r.above_ord if r.med_ord >= 1 else r.below_ord
            if i % 2 == 0:
                ax.add_patch(Rectangle((xname, i - 0.5), -xname + 1.42, 1.0, transform=tr, facecolor=GREY,
                                       edgecolor="none", clip_on=False, zorder=0))
            ax.plot([1, r.med_ord], [i, i], color=c, linewidth=1.3, zorder=2, solid_capstyle="butt")
            ax.scatter([r.med_ord], [i], s=10, facecolor=c, edgecolor=ce, linewidth=0.4, zorder=3)
            ax.text(xname + 0.03, i, f"{nm(r.a)} – {nm(r.b)}", transform=tr, fontsize=5.3, color=INK, ha="left", va="center")
            ax.text(1.17, i, f"{r.med_ord:.2f}", transform=tr, fontsize=5.3, color=INK, ha="right", va="center")
            ax.text(1.40, i, f"{same / r.cities * 100:.0f}%", transform=tr, fontsize=5.3, color=INK2, ha="right", va="center")
        ax.text(1.17, -1.0, "O / E2", transform=tr, fontsize=5, color=MUTED, ha="right", va="center")
        ax.text(1.40, -1.0, "cities", transform=tr, fontsize=5, color=MUTED, ha="right", va="center")
        ax.axvline(1, color=MUTED, linewidth=0.8, zorder=1)
        ax.set_xlim(*lim)
        ax.set_ylim(nshow - 0.5, -0.5)
        ax.set_yticks([])
        ax.set_xticks(ticks)
        ax.set_xlabel("Next door, O / E2 (median city)")
        style(ax, grid="x")
        ax.spines["left"].set_visible(False)
        panel_at(fig, fx(x0 - 1), yl + fy(hl) + 9 / 72 / fig.get_figheight(), "bc"[k], text)
    save(fig, a.out, "figS4_category_pairs")


def figS6(a):
    """Exact test at clear seams: one site between runs of at least k sites of two other functions."""
    from scipy.stats import spearmanr
    CS = read(a.base, "clear_seams/_groups.csv")
    CC = read(a.base, "clear_seams/_categories.csv")
    Lb = read(a.base, "linkers/R3/_linkers_labels.csv")
    if any(x is None for x in (CS, CC, Lb)):
        return
    H = 10 + 14 + 16 + 14 + 46 + 14
    fig = new_fig(H)
    fy = lambda mm: mm / H
    fx = lambda mm: mm / 180
    top = 1 - fy(10 + 14)
    hs = 16.0
    xs = [40.0, 112.0]
    for k_, x0 in zip((1, 2), xs):
        ax = fig.add_axes([fx(x0), top - fy(hs), fx(26), fy(hs)])
        g = (CS[CS.test == "T1_wedge"] if "test" in CS else CS)
        g = g[g.k == k_]
        vals = {k: (lambda d: (d.O / d.E)[d.E >= 5].values)(g[g.group == k]) for k in GROUP_KEYS}
        pooled = {k: g[g.group == k].O.sum() / g[g.group == k].E.sum() for k in GROUP_KEYS}
        lo, hi = (0.86, 1.14) if k_ == 1 else (0.6, 1.4)
        p_group_strip(ax, vals, lambda m: f"{m:.3f}", 1.06, 1.78, lo, hi, seed=90 + k_, labels=(k_ == 1), summary=pooled)
        tr = ax.get_yaxis_transform()
        ax.text(1.06, -1.0, "pooled", transform=tr, fontsize=5, color=MUTED, ha="left", va="center")
        n = {k: int(g[g.group == k].n.sum()) for k in GROUP_KEYS}
        for i, k in enumerate(GROUP_KEYS):
            ax.text(2.30, i, f"{n[k]:,}", transform=tr, fontsize=5.5, color=INK2, ha="right", va="center")
        ax.text(2.30, -1.0, "sites", transform=tr, fontsize=5, color=MUTED, ha="right", va="center")
        ax.set_xticks([0.9, 1.0, 1.1] if k_ == 1 else [0.75, 1.0, 1.25])
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
        ax.set_xlabel(f"Runs of at least {k_} site{'s' if k_ > 1 else ''} on each side,\nobserved / expected (cities)", labelpad=3)
        ax.spines["bottom"].set_visible(False)
        ax.spines["top"].set_visible(True)
    panel_at(fig, fx(3), 1 - fy(10) + 5 / 72 / fig.get_figheight(), "a",
             "One site between runs of two other functions, against the exact expectation")

    j = join_ranking(Lb)
    c1 = CC[CC.k == 1].groupby("label")[["n", "O", "E"]].sum()
    c1["r"] = c1.O / c1.E
    m = j.set_index("label")[["pooled_ratio"]].join(c1[["r"]]).dropna()
    rho = spearmanr(m.pooled_ratio, m.r).correlation
    yb = fy(14)
    ax = fig.add_axes([fx(40), yb, fx(52), fy(46)])
    refline(ax, x=1)
    refline(ax, y=1)
    lo, hi = 0.89, 1.085
    ax.plot([lo, hi], [lo, hi], color=LINE, linewidth=0.7, zorder=1)
    order = [l for l in m.index if not GROUP_OF.get(l)] + [l for l in m.index if GROUP_OF.get(l)]
    for l in order:
        c, ce = gcol(l)
        ax.scatter([m.pooled_ratio[l]], [np.clip(m.r[l], lo + 0.003, hi - 0.003)], s=10, facecolor=c, edgecolor=ce,
                   linewidth=0.4, zorder=3 if GROUP_OF.get(l) else 2)
    for l, (tx, ty, ha) in {"convenience_store": (0.93, 0.905, "left"), "restaurant": (0.985, 0.925, "left")}.items():
        if l in m.index:
            ax.annotate(lab(l), (m.pooled_ratio[l], m.r[l]), xytext=(tx, ty), textcoords="data", fontsize=5, color=INK2,
                        ha=ha, va="center", zorder=5, path_effects=HALO,
                        arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.4, shrinkA=1.5, shrinkB=2.2))
    ax.text(0.04, 0.96, f"Spearman ρ = {rho:.2f}\n{len(m)} categories", transform=ax.transAxes, fontsize=5.5, color=INK,
            ha="left", va="top", linespacing=1.3)
    ax.set_xlim(0.9, 1.06)
    ax.set_ylim(lo, hi)
    ax.set_xticks([0.9, 0.95, 1.0, 1.05], ["0.90", "0.95", "1", "1.05"])
    ax.set_xlabel("Joining two functions, O / N2\n(main measure, pooled)")
    ax.set_ylabel("Exact test at clear seams, O / E\n(runs of at least 1 site, pooled)")
    style(ax, grid="both")
    panel(ax, "b", "The two measures, category by category", dx=-pts_mm(37), dy=6)
    fig.legend(handles=group_handles(), loc="upper left", bbox_to_anchor=(fx(112), yb + fy(44)), ncol=1,
               handletextpad=0.2, borderaxespad=0, labelspacing=0.5, title="Groups defined before ranking",
               title_fontsize=5.5, alignment="left")
    save(fig, a.out, "figS6_clear_seams")



# ============================================================================= main
FIGS = {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5,
        "S1": figS1, "S2": figS2, "S3": figS3, "S4": figS4, "S5": figS5, "S6": figS6, "S7": figS7,
        "S8": figS8, "S9": figS9, "S10": figS10}


def main():
    ap = argparse.ArgumentParser(description="Figures of the revised manuscript (v8).")
    ap.add_argument("--base", default=os.path.join(REPO, "data", "output", "revision"))
    ap.add_argument("--checks", default=None, help="tables of the checks (default <base>/checks)")
    ap.add_argument("--input", default=os.path.join(REPO, "data", "input", "city_v2"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--map-city", default="london", help="city of Figs 1b and 2g")
    ap.add_argument("--map-km", type=float, default=2.5, help="side of the map window of Fig 2g (km)")
    ap.add_argument("--street", default=STREET_1B, help="segment id of the street of Fig 1b (in --map-city)")
    ap.add_argument("--land", default=os.path.join(REPO, "data", "input", "basemap", "ne_110m_land.geojson"),
                    help="land outline for the map of cities (Natural Earth, 1:110m)")
    a = ap.parse_args()
    a.checks = a.checks or os.path.join(a.base, "checks")
    a.out = a.out or os.path.join(a.base, "figures")
    for k, f in FIGS.items():
        if a.only and k not in a.only:
            continue
        print(f"Fig {k}")
        f(a.base, a.checks, a.out) if f.__code__.co_argcount == 3 else f(a)


if __name__ == "__main__":
    main()
