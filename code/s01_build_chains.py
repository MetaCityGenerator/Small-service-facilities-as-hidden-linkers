"""
Step s01 - build street functional chains (pipeline v2).

Changes relative to scripts/03_generate_chains.py (v1):
  * Each POI is assigned to ONE street segment: the nearest segment among those
    whose class-specific buffer contains it (v1 joined a POI to every buffer
    that contained it, so a POI could appear in several chains).
  * Only street-like road classes are used in the main specification.
    Motorway/trunk and non-street paths (footway, cycleway, path, steps, track,
    bridleway, unknown) are excluded; service roads are excluded from the main
    specification and tested in the sensitivity runs.
  * Geometry is projected to the city's local UTM zone (estimated from extent).
  * Optional sensitivity switches: buffer scale factor, uniform buffer width,
    v1-style "all buffers" assignment, extra road classes, POI confidence
    threshold.

Outputs (per city, per configuration):
  <out>/<config>/<city>/<city>_pois.parquet    one row per assigned POI
      columns: poi_id, street_id, pos (0-1 along segment), dist_m,
               category (Overture primary), confidence
  <out>/<config>/<city>/<city>_chains.parquet  one row per street segment with >=1 POI
      columns: street_id, street_class, street_length_m, n_poi,
               categories_chain ('|'-joined, ordered along the segment)
  <out>/<config>/<city>/<city>_segments.parquet  all eligible segments
      columns: street_id, street_class, street_length_m, n_poi  (n_poi may be 0)
  <out>/<config>/<city>/<city>_build_log.json

Usage:
  python code/s01_build_chains.py --input data/input/city --out data/output/revision \
         --config main amsterdam bordeaux
  python code/s01_build_chains.py --config all_sensitivity amsterdam
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, field, asdict

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
# Buffer widths (m) by Overture road class, as in the v1 code.
BUFFER_WIDTHS = {
    "motorway": 200,
    "trunk": 150,
    "primary": 100,
    "secondary": 75,
    "tertiary": 50,
    "unclassified": 50,   # v1 used the 50 m default for this class
    "residential": 25,
    "living_street": 15,
    "pedestrian": 15,
    "service": 30,
}
MAIN_CLASSES = ["primary", "secondary", "tertiary", "unclassified",
                "residential", "living_street", "pedestrian"]


@dataclass
class ChainConfig:
    name: str = "main"
    classes: list = field(default_factory=lambda: list(MAIN_CLASSES))
    buffer_scale: float = 1.0
    uniform_buffer: float | None = None   # if set, every class uses this width
    assignment: str = "nearest"           # "nearest" (v2) or "all" (v1 behaviour)
    min_confidence: float | None = None    # Overture place confidence threshold
    drop_closed: bool = True               # drop places whose operating_status is not 'open'
                                           # (field exists in Overture releases from 2026)
    max_stack: int | None = 10             # drop POIs whose exact coordinate is shared by
                                           # >= max_stack POIs (geocoding artefacts); None = keep


    def width(self, cls: str) -> float:
        if self.uniform_buffer is not None:
            return float(self.uniform_buffer)
        return BUFFER_WIDTHS.get(cls, 50) * self.buffer_scale


CONFIGS = {
    "main": ChainConfig(),
    # buffer width sensitivity (Reviewer 2, point 6; Reviewer 1, point 14)
    "buf_x0.5": ChainConfig(name="buf_x0.5", buffer_scale=0.5),
    "buf_x0.75": ChainConfig(name="buf_x0.75", buffer_scale=0.75),
    "buf_x1.25": ChainConfig(name="buf_x1.25", buffer_scale=1.25),
    "buf_uniform25": ChainConfig(name="buf_uniform25", uniform_buffer=25),
    "buf_uniform50": ChainConfig(name="buf_uniform50", uniform_buffer=50),
    # road-class sensitivity
    "with_motorway_trunk": ChainConfig(name="with_motorway_trunk",
                                       classes=MAIN_CLASSES + ["motorway", "trunk"]),
    "with_service": ChainConfig(name="with_service", classes=MAIN_CLASSES + ["service"]),
    # assignment sensitivity (v1 behaviour: POI joins every containing buffer)
    "assign_all": ChainConfig(name="assign_all", assignment="all"),
    # data-quality sensitivity (Reviewer 2, point 2)
    "conf_0.5": ChainConfig(name="conf_0.5", min_confidence=0.5),
    "conf_0.7": ChainConfig(name="conf_0.7", min_confidence=0.7),
    "no_stack_filter": ChainConfig(name="no_stack_filter", max_stack=None),
}
SENSITIVITY = [k for k in CONFIGS if k != "main"]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _primary_category(cat) -> str | None:
    if cat is None or (isinstance(cat, float) and np.isnan(cat)):
        return None
    if isinstance(cat, dict):
        return cat.get("primary")
    if isinstance(cat, str):  # stringified dict in some exports
        try:
            import ast
            return ast.literal_eval(cat).get("primary")
        except Exception:
            return None
    return None


def load_taxonomy_csv(path: str | None) -> dict:
    """Old (pre-2026-09) Overture category list: code -> [level1, level2, ...]."""
    hier = {}
    if not path or not os.path.exists(path):
        return hier
    with open(path, encoding="utf-8-sig") as f:
        next(f)
        for line in f:
            if ";" in line:
                code, tax = line.strip().split(";", 1)
                hier[code.strip()] = [t.strip() for t in tax.strip().strip("[]").split(",")]
    return hier


def extract_categories(places: pd.DataFrame, hier: dict) -> pd.DataFrame:
    """Return primary category and level-1 / level-2 labels for every place.

    Works with both Overture place schemas:
      * releases up to 2026-08: `categories.primary`, hierarchy looked up in the
        category CSV (data/input/overture_categories.csv)
      * releases from 2026-09-23 (schema v2.0.0): `taxonomy.primary` and
        `taxonomy.hierarchy` (ordered from the top level down to the primary)
    """
    if "taxonomy" in places.columns:
        def parse(t):
            if t is None or (isinstance(t, float) and np.isnan(t)):
                return None, None
            prim = t.get("primary")
            h = t.get("hierarchy")
            h = list(h) if h is not None and len(h) else ([prim] if prim else None)
            return prim, h
        parsed = places["taxonomy"].map(parse)
        prim = parsed.map(lambda x: x[0])
        hlist = parsed.map(lambda x: x[1])
        schema = "taxonomy"
    else:
        if "category" in places.columns:            # slim export
            prim = places["category"]
        else:
            prim = places["categories"].map(_primary_category)
        hlist = prim.map(lambda c: hier.get(c, [c]) if isinstance(c, str) and c else None)
        schema = "categories"
    l1 = hlist.map(lambda h: h[0] if h else None)
    l2 = hlist.map(lambda h: (h[1] if len(h) > 1 else h[-1]) if h else None)
    return pd.DataFrame({"category": prim.values, "l1": l1.values, "l2": l2.values},
                        index=places.index), schema


def _read_geo(path: str) -> gpd.GeoDataFrame:
    """Read GeoParquet; fall back to plain parquet with a WKB 'geometry' column."""
    try:
        return gpd.read_parquet(path)
    except ValueError:
        df = pd.read_parquet(path)
        return gpd.GeoDataFrame(df, geometry=shapely.from_wkb(df["geometry"].values), crs=4326)


def _first_existing(*paths):
    for p in paths:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(paths[0])


def load_city(input_root: str, city: str):
    folder = os.path.join(input_root, city)
    places = _read_geo(_first_existing(os.path.join(folder, f"{city}_place.geoparquet"),
                                       os.path.join(folder, f"{city}_place_slim.parquet")))
    segs = _read_geo(_first_existing(os.path.join(folder, f"{city}_segments_clipped.geoparquet"),
                                     os.path.join(folder, f"{city}_segments_slim.parquet")))
    if places.crs is None:
        places = places.set_crs(4326)
    if segs.crs is None:
        segs = segs.set_crs(4326)
    utm = segs.to_crs(4326).estimate_utm_crs()
    places = places.to_crs(utm)
    segs = segs.to_crs(utm)
    return places, segs, utm


def build_chains(places: gpd.GeoDataFrame, segs: gpd.GeoDataFrame, cfg: ChainConfig,
                 hier: dict | None = None):
    log = {}
    # ---- POIs
    cats, schema = extract_categories(places, hier or {})
    pl = gpd.GeoDataFrame(places[["id", "confidence"]].join(cats),
                          geometry=places.geometry, crs=places.crs)
    log["place_schema"] = schema
    log["poi_total"] = int(len(pl))
    if "operating_status" in places.columns:
        st = places["operating_status"].astype("string")
        log["operating_status_counts"] = {str(k): int(v) for k, v in
                                          st.value_counts(dropna=False).items()}
        if cfg.drop_closed:
            pl = pl[(st.isna() | (st == "open")).values]
    log["poi_after_status"] = int(len(pl))
    pl = pl[pl["category"].notna() & ~pl["category"].isin(["", "nan", "None", "Null"])
            & pl["l2"].notna()]
    log["poi_with_category"] = int(len(pl))
    if cfg.min_confidence is not None:
        pl = pl[pl["confidence"] >= cfg.min_confidence]
    log["poi_after_confidence"] = int(len(pl))
    pl = pl[pl.geometry.geom_type == "Point"].reset_index(drop=True)
    # stacked POIs: many records at one identical coordinate are geocoding artefacts
    # (e.g. a building or district centroid) and have no meaningful order along a street
    key = pd.Series(np.round(pl.geometry.x.values, 2).astype(str)) + "," + \
          pd.Series(np.round(pl.geometry.y.values, 2).astype(str))      # 1 cm in projected metres
    stack = key.map(key.value_counts()).values
    log["poi_in_stacks_ge2"] = int((stack >= 2).sum())
    log["poi_in_stacks_ge10"] = int((stack >= 10).sum())
    if cfg.max_stack is not None:
        pl = pl[stack < cfg.max_stack].reset_index(drop=True)
    log["poi_after_stack_filter"] = int(len(pl))

    # ---- segments
    sg = segs[["id", "class", "geometry"]].copy()
    log["segments_total"] = int(len(sg))
    sg = sg[sg["class"].isin(cfg.classes)]
    sg = sg[~sg.geometry.is_empty & sg.geometry.notna()]
    # merge multi-part geometries so that projection along the line is defined
    sg["geometry"] = shapely.line_merge(sg.geometry.values)
    sg = sg.reset_index(drop=True)
    sg["street_length_m"] = sg.geometry.length
    sg = sg[sg["street_length_m"] > 0].reset_index(drop=True)
    log["segments_eligible"] = int(len(sg))
    log["segment_classes"] = sg["class"].value_counts().to_dict()

    # ---- candidate assignment: POI within class-specific buffer
    widths = sg["class"].map(cfg.width).astype(float).values
    buf = gpd.GeoDataFrame({"seg_idx": np.arange(len(sg))},
                           geometry=sg.geometry.buffer(widths), crs=sg.crs)
    cand = gpd.sjoin(pl[["geometry"]].reset_index().rename(columns={"index": "poi_idx"}),
                     buf, predicate="within", how="inner")[["poi_idx", "seg_idx"]]
    pts = pl.geometry.values[cand["poi_idx"].values]
    lines = sg.geometry.values[cand["seg_idx"].values]
    cand["dist_m"] = shapely.distance(pts, lines)
    log["poi_candidate_pairs"] = int(len(cand))

    if cfg.assignment == "nearest":
        cand = cand.sort_values(["poi_idx", "dist_m"], kind="mergesort")
        cand = cand.drop_duplicates("poi_idx", keep="first")
    elif cfg.assignment != "all":
        raise ValueError(cfg.assignment)
    log["poi_assigned"] = int(cand["poi_idx"].nunique())
    log["poi_assignment_rows"] = int(len(cand))
    log["share_poi_assigned"] = round(log["poi_assigned"] / max(log["poi_after_stack_filter"], 1), 4)

    # ---- position along the street (0 = start, 1 = end)
    pts = pl.geometry.values[cand["poi_idx"].values]
    lines = sg.geometry.values[cand["seg_idx"].values]
    cand["pos"] = shapely.line_locate_point(lines, pts, normalized=True)

    pois = pd.DataFrame({
        "poi_id": pl["id"].values[cand["poi_idx"].values],
        "street_id": sg["id"].values[cand["seg_idx"].values],
        "seg_idx": cand["seg_idx"].values,
        "pos": cand["pos"].values,
        "dist_m": cand["dist_m"].values,
        "category": pl["category"].values[cand["poi_idx"].values],
        "l1": pl["l1"].values[cand["poi_idx"].values],
        "l2": pl["l2"].values[cand["poi_idx"].values],
        "confidence": pl["confidence"].values[cand["poi_idx"].values],
    })
    # stable order: by street, then position, then id (ties broken deterministically)
    pois = pois.sort_values(["seg_idx", "pos", "poi_id"], kind="mergesort").reset_index(drop=True)

    chains = (pois.groupby("seg_idx", sort=False)
                  .agg(n_poi=("category", "size"),
                       categories_chain=("category", lambda x: "|".join(x)),
                       l1_chain=("l1", lambda x: "|".join(x)),
                       l2_chain=("l2", lambda x: "|".join(x)))
                  .reset_index())
    chains["street_id"] = sg["id"].values[chains["seg_idx"].values]
    chains["street_class"] = sg["class"].values[chains["seg_idx"].values]
    chains["street_length_m"] = sg["street_length_m"].values[chains["seg_idx"].values]
    chains = chains[["street_id", "street_class", "street_length_m", "n_poi",
                     "categories_chain", "l1_chain", "l2_chain"]]

    seg_tab = pd.DataFrame({"street_id": sg["id"].values, "street_class": sg["class"].values,
                            "street_length_m": sg["street_length_m"].values})
    seg_tab["n_poi"] = np.bincount(pois["seg_idx"].values, minlength=len(sg))
    log["chains_nonempty"] = int(len(chains))
    log["chains_n_ge3"] = int((chains["n_poi"] >= 3).sum())
    return pois.drop(columns=["seg_idx"]), chains, seg_tab, log


def run(city: str, cfg: ChainConfig, input_root: str, out_root: str, cache=None, hier=None):
    t0 = time.time()
    if cache is not None and city in cache:
        places, segs, utm = cache[city]
    else:
        places, segs, utm = load_city(input_root, city)
        if cache is not None:
            cache[city] = (places, segs, utm)
    pois, chains, seg_tab, log = build_chains(places, segs, cfg, hier)
    out = os.path.join(out_root, cfg.name, city)
    os.makedirs(out, exist_ok=True)
    pois.to_parquet(os.path.join(out, f"{city}_pois.parquet"), index=False)
    chains.to_parquet(os.path.join(out, f"{city}_chains.parquet"), index=False)
    seg_tab.to_parquet(os.path.join(out, f"{city}_segments.parquet"), index=False)
    log.update({"city": city, "config": asdict(cfg), "crs": utm.to_string(),
                "seconds": round(time.time() - t0, 1)})
    with open(os.path.join(out, f"{city}_build_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, default=str)
    print(f"[{cfg.name}] {city}: {log['poi_assigned']}/{log['poi_after_stack_filter']} POIs assigned "
          f"({log['poi_in_stacks_ge10']} stacked POIs), "
          f"{log['chains_nonempty']} chains ({log['chains_n_ge3']} with >=3 POIs), {log['seconds']} s")
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cities", nargs="*")
    ap.add_argument("--input", default="data/input/city")
    ap.add_argument("--out", default="data/output/revision/chains")
    ap.add_argument("--taxonomy", default="data/input/overture_categories.csv",
                    help="category CSV, only used for pre-2026-09 releases (categories field)")
    ap.add_argument("--config", default="main",
                    help="config name, comma-separated list, or 'all_sensitivity'")
    a = ap.parse_args()
    cities = a.cities or sorted(d for d in os.listdir(a.input)
                                if os.path.isdir(os.path.join(a.input, d)))
    names = SENSITIVITY if a.config == "all_sensitivity" else a.config.split(",")
    cache = {}
    hier = load_taxonomy_csv(a.taxonomy)
    for city in cities:
        for n in names:
            try:
                run(city, CONFIGS[n], a.input, a.out, cache, hier)
            except FileNotFoundError as e:
                print(f"skip {city}: {e}", flush=True)
                break
            except Exception as e:                   # keep going; report the failure
                print(f"FAILED {city} [{n}]: {type(e).__name__}: {e}", flush=True)
        cache.pop(city, None)


if __name__ == "__main__":
    main()
