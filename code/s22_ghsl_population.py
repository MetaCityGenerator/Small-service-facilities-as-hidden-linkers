"""
Step s22 - population of the 51 study cities from the GHSL Urban Centre Database.

Reviewers asked for the population of each city (Table 1). The study areas are bounding boxes,
not administrative units, so we report the population of the urban centre that the study area
lies in: the GHSL Urban Centre Database R2024A (European Commission, Joint Research Centre),
population in 2025 (GC_POP_TOT_2025), urban centres delimited on the 1 km grid of the Degree of
Urbanisation. Each study box is projected to World Mollweide (ESRI:54009, the CRS of the database)
and matched to the urban centre with which it overlaps most. The output also gives the share of the
box inside that centre and the share of the centre inside the box, so that partial coverage can be
reported. Kyoto's box lies in the urban centre that GHSL names Osaka (the Keihanshin conurbation);
Table 1 marks it.

Input   data/input/ghsl/GHS_UCDB_GLOBE_R2024A_V1_2.zip (or the .gpkg inside it)
        data/input/city_v2/download_summary.csv (city, name, bbox of every study area)
Output  data/output/revision/ghsl/ghsl_population_match.csv

Usage   python code/s22_ghsl_population.py
        python code/s22_ghsl_population.py --ghsl G:/005_code/023_citychain/031_cityChain/data/input/ghsl/GHS_UCDB_GLOBE_R2024A_V1_2.zip

Needs   pandas, shapely >= 2, pyproj (installed with geopandas).
"""
import argparse, json, os, sqlite3, tempfile, zipfile

import pandas as pd
import pyproj
from shapely import wkb
from shapely.geometry import box
from shapely.ops import transform

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLE = "GHSL_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A"
FIELDS = "geom, ID_UC_G0, GC_UCN_MAI_2025, GC_CNT_GAD_2025, GC_UCA_KM2_2025, GC_POP_TOT_2025"


def gpkg_path(path, tmp):
    """Return a path to the GeoPackage, extracting it from the GHSL zip if needed."""
    if path.lower().endswith(".gpkg"):
        return path
    with zipfile.ZipFile(path) as z:
        name = [n for n in z.namelist() if n.lower().endswith(".gpkg")][0]
        z.extract(name, tmp)
        return os.path.join(tmp, name)


def text(s):
    """Some names in the database are UTF-8 read as Latin-1 (e.g. 'CÃ´te d'Ivoire'); repair them."""
    try:
        return s.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError, AttributeError):
        return s


def geometry(blob):
    """Decode a GeoPackage geometry blob (header + envelope + WKB)."""
    flags = blob[3]
    envelope = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(flags >> 1) & 7]
    return wkb.loads(bytes(blob[8 + envelope:]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ghsl", default=os.path.join(ROOT, "data", "input", "ghsl", "GHS_UCDB_GLOBE_R2024A_V1_2.zip"))
    ap.add_argument("--cities", default=os.path.join(ROOT, "data", "input", "city_v2", "download_summary.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "output", "revision", "ghsl", "ghsl_population_match.csv"))
    a = ap.parse_args()

    cities = pd.read_csv(a.cities)
    to_moll = pyproj.Transformer.from_crs("EPSG:4326", "ESRI:54009", always_xy=True).transform
    with tempfile.TemporaryDirectory() as tmp:
        con = sqlite3.connect(gpkg_path(a.ghsl, tmp))
        centres = [(uid, text(name), text(cnt), km2, pop, geometry(g))
                   for g, uid, name, cnt, km2, pop in con.execute(f'select {FIELDS} from "{TABLE}"')]
        con.close()
    print(f"{len(centres):,} urban centres read")

    rows = []
    for _, c in cities.iterrows():
        x0, y0, x1, y1 = json.loads(c.bbox)
        b = transform(to_moll, box(x0, y0, x1, y1))
        best = None
        for uid, name, cnt, km2, pop, geom in centres:
            if not geom.envelope.intersects(b):
                continue
            overlap = geom.intersection(b).area
            if overlap > 0 and (best is None or overlap > best[0]):
                best = (overlap, uid, name, cnt, km2, pop, geom)
        row = dict(city=c.city, name=c["name"], bbox_km2=round(b.area / 1e6, 1))
        if best is None:
            print(f"{c.city:15s} no urban centre overlaps the study area")
        else:
            overlap, uid, name, cnt, km2, pop, geom = best
            row.update(uc_id=uid, uc_name=name, uc_country=cnt, uc_km2=round(km2, 1), pop_2025=round(pop),
                       pop_m=round(pop / 1e6, 2), bbox_in_uc=round(overlap / b.area, 2),
                       uc_in_bbox=round(overlap / geom.area, 2))
            print(f"{c.city:15s} {name:28s} {cnt:16s} {pop / 1e6:6.2f} M  box in centre {overlap / b.area:.2f}"
                  f"  centre in box {overlap / geom.area:.2f}")
        rows.append(row)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("written", a.out)


if __name__ == "__main__":
    main()
