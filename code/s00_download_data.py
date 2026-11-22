"""
Download and clip the input data for all study cities from ONE Overture release.

    python code/s00_download_data.py --list-releases
    python code/s00_download_data.py --release 2026-09-23.0
    python code/s00_download_data.py --release 2026-09-23.0 nairobi accra     # selected cities
    python code/s00_download_data.py --release latest
        # 'latest' is resolved ONCE and saved to data/input/city_v2/RELEASE.txt;
        # later runs reuse that version, so all cities stay on the same release

Writes to data/input/city_v2/<city>/:
    <city>_place.geoparquet              Overture places in the city bbox
    <city>_segment.geoparquet            Overture transportation segments in the bbox
    <city>_segments_clipped.geoparquet   road segments clipped to the bbox
    download_info.json                   release, bbox, date, feature counts

Files that already exist are skipped, so the script can simply be re-run after an
interruption. Delete a city's folder to download it again.
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cities import CITIES  # noqa: E402

ORIGINAL_38 = [
    "amsterdam", "bangalore", "bangkok", "bordeaux", "cairo", "cambridge_uk", "freiburg",
    "fukuoka", "guadalajara", "jakarta", "kochi_japan", "kyoto", "lagos", "lima", "ljubljana",
    "london", "lucerne", "lyon", "manila", "medellin", "mexico_city", "milan", "montreal",
    "mumbai", "munich", "new_york", "paris", "portland", "porto", "san_francisco", "sao_paulo",
    "seoul", "singapore", "taipei", "tokyo", "toronto", "utrecht", "vienna",
]
NEW_AFRICA = ["nairobi", "addis_ababa", "dar_es_salaam", "kampala", "kigali", "kinshasa",
              "accra", "abidjan", "dakar", "casablanca", "tunis", "johannesburg", "cape_town"]
STUDY_CITIES = ORIGINAL_38 + NEW_AFRICA

OUT_ROOT = "data/input/city_v2"


def overture(args):
    cmd = [sys.executable, "-m", "overturemaps"] + args
    print("   ", " ".join(cmd[2:]), flush=True)
    subprocess.run(cmd, check=True)


def clip_segments(seg_path, out_path, bbox):
    import geopandas as gpd
    from shapely.geometry import box
    gdf = gpd.read_parquet(seg_path).to_crs(4326)
    gdf = gdf[gdf["subtype"] == "road"]
    b = box(*bbox)
    gdf = gdf[gdf.geometry.intersects(b)].copy()
    gdf["geometry"] = gdf.geometry.clip(b)
    gdf = gdf[~gdf.geometry.is_empty]
    gdf[["id", "subtype", "class", "geometry"]].to_parquet(out_path)
    return len(gdf)


def prepare_city(city, release):
    info = CITIES[city]
    bbox = info["bbox"]
    folder = os.path.join(OUT_ROOT, city)
    os.makedirs(folder, exist_ok=True)
    meta_path = os.path.join(folder, "download_info.json")
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}
    if meta.get("release") not in (None, release):
        raise RuntimeError(f"{city}: folder holds release {meta['release']}, not {release}. "
                           f"Delete {folder} to download again.")
    for t in ("place", "segment"):
        out = os.path.join(folder, f"{city}_{t}.geoparquet")
        if os.path.exists(out):
            print(f"  {t}: exists, skipped")
            continue
        tmp = out.replace(".geoparquet", ".partial.geoparquet")
        overture(["download", f"--bbox={bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}",
                  "-f", "geoparquet", f"--type={t}", "-r", release, "-o", tmp])
        os.replace(tmp, out)
        time.sleep(1)
    clipped = os.path.join(folder, f"{city}_segments_clipped.geoparquet")
    if not os.path.exists(clipped):
        n_roads = clip_segments(os.path.join(folder, f"{city}_segment.geoparquet"), clipped, bbox)
    else:
        n_roads = meta.get("n_road_segments_clipped")
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(os.path.join(folder, f"{city}_place.geoparquet"))
    cols = pf.schema_arrow.names
    meta.update({"city": city, "name": info["name"], "bbox": list(bbox), "release": release,
                 "downloaded": meta.get("downloaded") or time.strftime("%Y-%m-%d %H:%M:%S"),
                 "n_places": pf.metadata.num_rows, "n_road_segments_clipped": n_roads,
                 "place_category_field": "taxonomy" if "taxonomy" in cols else
                                         ("categories" if "categories" in cols else "MISSING"),
                 "has_operating_status": "operating_status" in cols})
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"  places={meta['n_places']:,}  road segments={n_roads:,}  "
          f"category field={meta['place_category_field']}")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cities", nargs="*")
    ap.add_argument("--release", help="Overture release, e.g. 2026-09-23.0")
    ap.add_argument("--list-releases", action="store_true")
    a = ap.parse_args()
    if a.list_releases:
        overture(["releases", "list"])
        return
    if not a.release:
        sys.exit("Please give --release (see --list-releases). Use the same release for all cities.")
    os.makedirs(OUT_ROOT, exist_ok=True)
    rel_file = os.path.join(OUT_ROOT, "RELEASE.txt")
    if a.release == "latest":
        if os.path.exists(rel_file):
            a.release = open(rel_file, encoding="utf-8").read().strip()
            print(f"Using the release recorded in {rel_file}: {a.release}")
        else:
            from overturemaps.core import get_latest_release
            a.release = get_latest_release()
            print(f"Latest Overture release: {a.release}")
    if os.path.exists(rel_file) and open(rel_file, encoding="utf-8").read().strip() != a.release:
        sys.exit(f"{rel_file} says {open(rel_file, encoding="utf-8").read().strip()}; refusing to mix releases.")
    with open(rel_file, "w", encoding="utf-8") as f:
        f.write(a.release)
    cities = a.cities or STUDY_CITIES
    missing = [c for c in cities if c not in CITIES]
    if missing:
        sys.exit(f"Not in code/cities.py: {missing}")
    rows, failed = [], []
    for i, c in enumerate(cities, 1):
        print(f"\n[{i}/{len(cities)}] {CITIES[c]['name']}", flush=True)
        try:
            rows.append(prepare_city(c, a.release))
        except Exception as e:  # keep going, report at the end
            print(f"  FAILED: {e}")
            failed.append(c)
    os.makedirs(OUT_ROOT, exist_ok=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(os.path.join(OUT_ROOT, "download_summary.csv"), index=False)
    print(f"\nDone: {len(rows)} cities ready, {len(failed)} failed {failed if failed else ''}")
    print(f"Summary: {os.path.join(OUT_ROOT, 'download_summary.csv')}")
    if failed:
        print("Re-run the same command to retry the failed cities.")


if __name__ == "__main__":
    main()
