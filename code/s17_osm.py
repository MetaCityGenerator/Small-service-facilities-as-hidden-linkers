"""
Step s17 - does the street grammar depend on the POI source? A replication with
OpenStreetMap POIs on the same streets, in six cities from six regions.

Overture places come from commercial and platform sources (Meta, Microsoft, Foursquare and
others). OpenStreetMap is mapped independently, by volunteers. We keep the street network
(Overture segments, themselves built from OSM roads) and replace the POIs: OSM shops, offices,
crafts, health care, and establishment-type amenities, leisure and tourism features are mapped
to the Overture level-1 domains and level-2 categories (crosswalk below; unmatched shop values
go to specialty_store, other unmatched values to the domain's generic label), then the same
chain, site and sequence code is run on them.

Steps (each takes city names, or --all for the six default cities):
  --download   OSM features -> data/input/city_osm/<city>/<city>_osm.json.gz (raw) and
               <city>_place.geoparquet (one row per POI: id, geometry, osm_tag, l1, l2, and a
               'taxonomy' struct so that the s01 code reads it like an Overture file).
               Source: the ohsome API (HeiGIT; default), a fixed OSM snapshot (--osm-time,
               default 2026-07-27T09:00Z, the latest available in October 2026), so the download
               is reproducible; or the live Overpass API (--source overpass). Both give each
               feature's tags and the centre of its bounding box; downloads are tiled and resume.
  --build      chains on the city's Overture segments (s01, main configuration) ->
               data/output/revision/chains_osm/main/<city>/
  --grid       coverage: POIs per 500 m cell and per letter, Overture vs OSM ->
               data/output/revision/osm/<city>_grid.csv
  --compare    the key measures, Overture vs OSM, city by city, from the per-city outputs of
               s04, s10, s11, s12 and s13 run on chains_osm (commands in README.md) ->
               data/output/revision/osm/_comparison.csv, _report.txt

Usage  python code/s17_osm.py --download --all
       python code/s17_osm.py --build --all
       (s04, s10, s11, s12, s13 with --chains data/output/revision/chains_osm ...)
       python code/s17_osm.py --grid --all
       python code/s17_osm.py --compare
OSM data (c) OpenStreetMap contributors, ODbL.
"""
import argparse
import gzip
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CITIES = ["paris", "san_francisco", "kyoto", "medellin", "nairobi", "bangalore"]
OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]
OHSOME = "https://api.ohsome.org/v1/elements/bbox"
OSM_TIME = "2026-07-27T09:00:00Z"
UA = "cityChain-revision/1.0 (academic research; street sequences of POIs)"

# ----------------------------------------------------------------------------- crosswalk
# (key, value) -> (level 1, level 2), following where Overture puts the same kind of place
# (checked against the Overture categories in London, 2026-09-23.1).
AMENITY = {
    "restaurant": ("food_and_drink", "restaurant"),
    "fast_food": ("food_and_drink", "casual_eatery"), "food_court": ("food_and_drink", "casual_eatery"),
    "cafe": ("food_and_drink", "casual_eatery"), "ice_cream": ("food_and_drink", "casual_eatery"),
    "internet_cafe": ("food_and_drink", "casual_eatery"),
    "bar": ("food_and_drink", "alcoholic_beverage_venue"), "pub": ("food_and_drink", "alcoholic_beverage_venue"),
    "biergarten": ("food_and_drink", "alcoholic_beverage_venue"),
    "nightclub": ("arts_and_entertainment", "nightlife_venue"),
    "bank": ("services_and_business", "financial_service"),
    "bureau_de_change": ("services_and_business", "financial_service"),
    "money_transfer": ("services_and_business", "financial_service"),
    "pharmacy": ("shopping", "specialty_store"),
    "clinic": ("health_care", "outpatient_care_facility"), "doctors": ("health_care", "outpatient_care_facility"),
    "dentist": ("health_care", "outpatient_care_facility"), "hospital": ("health_care", "hospital"),
    "nursing_home": ("health_care", "health_care"),
    "veterinary": ("lifestyle_services", "animal_or_pet_service"),
    "school": ("education", "place_of_learning"), "kindergarten": ("education", "place_of_learning"),
    "college": ("education", "place_of_learning"), "university": ("education", "educational_facility"),
    "language_school": ("education", "place_of_learning"), "music_school": ("education", "place_of_learning"),
    "driving_school": ("education", "place_of_learning"), "prep_school": ("education", "place_of_learning"),
    "library": ("education", "library"),
    "childcare": ("services_and_business", "family_service"),
    "community_centre": ("community_and_government", "social_or_community_service"),
    "social_centre": ("community_and_government", "social_or_community_service"),
    "social_facility": ("community_and_government", "social_or_community_service"),
    "townhall": ("community_and_government", "government_office"),
    "courthouse": ("community_and_government", "government_office"),
    "police": ("community_and_government", "public_safety_service"),
    "fire_station": ("community_and_government", "public_safety_service"),
    "post_office": ("services_and_business", "shipping_or_delivery_service"),
    "place_of_worship": ("cultural_and_historic", "place_of_worship"),
    "marketplace": ("shopping", "market"),
    "theatre": ("arts_and_entertainment", "performing_arts_venue"),
    "arts_centre": ("arts_and_entertainment", "performing_arts_venue"),
    "cinema": ("arts_and_entertainment", "movie_theater"),
    "events_venue": ("arts_and_entertainment", "event_venue"),
    "conference_centre": ("arts_and_entertainment", "event_venue"),
    "casino": ("arts_and_entertainment", "gaming_venue"),
    "fuel": ("travel_and_transportation", "fueling_station"),
    "car_wash": ("travel_and_transportation", "vehicle_service"),
    "vehicle_inspection": ("travel_and_transportation", "vehicle_service"),
    "car_rental": ("services_and_business", "rental_service"),
    "bicycle_rental": ("services_and_business", "rental_service"),
    "taxi": ("travel_and_transportation", "ground_transport_facility_or_service"),
    "bus_station": ("travel_and_transportation", "ground_transport_facility_or_service"),
    "ferry_terminal": ("travel_and_transportation", "water_transport_facility_or_service"),
    "parking": ("travel_and_transportation", "parking"),       # kept only when named (see below)
    "coworking_space": ("services_and_business", "professional_service"),
    "studio": ("services_and_business", "media_service"),
    "dojo": ("sports_and_recreation", "sport_or_recreation_club"),
}
SHOP = {
    "convenience": ("shopping", "convenience_store"), "newsagent": ("shopping", "convenience_store"),
    "kiosk": ("shopping", "kiosk"),
    "supermarket": ("shopping", "food_and_beverage_store"), "greengrocer": ("shopping", "food_and_beverage_store"),
    "butcher": ("shopping", "food_and_beverage_store"), "deli": ("shopping", "food_and_beverage_store"),
    "alcohol": ("shopping", "food_and_beverage_store"), "beverages": ("shopping", "food_and_beverage_store"),
    "wine": ("shopping", "food_and_beverage_store"), "confectionery": ("shopping", "food_and_beverage_store"),
    "chocolate": ("shopping", "food_and_beverage_store"), "seafood": ("shopping", "food_and_beverage_store"),
    "cheese": ("shopping", "food_and_beverage_store"), "tea": ("shopping", "food_and_beverage_store"),
    "coffee": ("shopping", "food_and_beverage_store"), "frozen_food": ("shopping", "food_and_beverage_store"),
    "spices": ("shopping", "food_and_beverage_store"), "health_food": ("shopping", "food_and_beverage_store"),
    "dairy": ("shopping", "food_and_beverage_store"), "farm": ("shopping", "food_and_beverage_store"),
    "food": ("shopping", "food_and_beverage_store"), "tobacco": ("shopping", "food_and_beverage_store"),
    "water": ("shopping", "food_and_beverage_store"), "nuts": ("shopping", "food_and_beverage_store"),
    "bakery": ("food_and_drink", "casual_eatery"), "pastry": ("food_and_drink", "casual_eatery"),
    "clothes": ("shopping", "fashion_and_apparel_store"), "shoes": ("shopping", "fashion_and_apparel_store"),
    "fashion_accessories": ("shopping", "fashion_and_apparel_store"), "bag": ("shopping", "fashion_and_apparel_store"),
    "boutique": ("shopping", "fashion_and_apparel_store"), "jewelry": ("shopping", "fashion_and_apparel_store"),
    "watches": ("shopping", "fashion_and_apparel_store"), "leather": ("shopping", "fashion_and_apparel_store"),
    "fabric": ("shopping", "specialty_store"),
    "car": ("shopping", "vehicle_dealer"), "motorcycle": ("shopping", "vehicle_dealer"),
    "truck": ("shopping", "vehicle_dealer"),
    "second_hand": ("shopping", "second_hand_store"), "charity": ("shopping", "second_hand_store"),
    "mall": ("shopping", "shopping_mall"), "department_store": ("shopping", "department_store"),
    "variety_store": ("shopping", "discount_store"), "wholesale": ("shopping", "warehouse_club_store"),
    "hairdresser": ("lifestyle_services", "personal_or_beauty_service"),
    "beauty": ("lifestyle_services", "personal_or_beauty_service"),
    "tattoo": ("lifestyle_services", "personal_or_beauty_service"),
    "massage": ("lifestyle_services", "wellness_service"),
    "pet_grooming": ("lifestyle_services", "animal_or_pet_service"),
    "laundry": ("services_and_business", "laundry_service"), "dry_cleaning": ("services_and_business", "laundry_service"),
    "travel_agency": ("travel_and_transportation", "travel_service"),
    "estate_agent": ("services_and_business", "real_estate_service"),
    "copyshop": ("services_and_business", "printing_service"),
    "funeral_directors": ("services_and_business", "family_service"),
    "car_repair": ("travel_and_transportation", "vehicle_service"),
    "tyres": ("travel_and_transportation", "vehicle_service"),
    "motorcycle_repair": ("travel_and_transportation", "vehicle_service"),
    "mobile_phone_repair": ("services_and_business", "technical_service"),
    "computer_repair": ("services_and_business", "technical_service"),
}
SHOP_SKIP = {"vacant", "no", "yes;vacant", "disused", "closed"}
OFFICE = {
    "lawyer": ("services_and_business", "legal_service"), "notary": ("services_and_business", "legal_service"),
    "estate_agent": ("services_and_business", "real_estate_service"),
    "accountant": ("services_and_business", "financial_service"),
    "tax_advisor": ("services_and_business", "financial_service"),
    "financial": ("services_and_business", "financial_service"),
    "financial_advisor": ("services_and_business", "financial_service"),
    "insurance": ("services_and_business", "financial_service"),
    "it": ("services_and_business", "technical_service"),
    "telecommunication": ("services_and_business", "telecommunications_service"),
    "company": ("services_and_business", "corporate_or_business_office"),
    "yes": ("services_and_business", "corporate_or_business_office"),
    "architect": ("services_and_business", "professional_service"),
    "engineer": ("services_and_business", "professional_service"),
    "consulting": ("services_and_business", "professional_service"),
    "advertising_agency": ("services_and_business", "professional_service"),
    "employment_agency": ("services_and_business", "professional_service"),
    "coworking": ("services_and_business", "professional_service"),
    "travel_agent": ("travel_and_transportation", "travel_service"),
    "newspaper": ("services_and_business", "media_service"), "publisher": ("services_and_business", "media_service"),
    "ngo": ("community_and_government", "civic_organization"),
    "association": ("community_and_government", "civic_organization"),
    "charity": ("community_and_government", "civic_organization"),
    "political_party": ("community_and_government", "civic_organization"),
    "religion": ("cultural_and_historic", "religious_organization"),
    "government": ("community_and_government", "government_office"),
    "diplomatic": ("community_and_government", "government_office"),
    "educational_institution": ("education", "educational_service"),
    "therapist": ("health_care", "outpatient_care_facility"),
    "physician": ("health_care", "outpatient_care_facility"),
}
CRAFT = {"photographer": ("services_and_business", "media_service"),
         "tailor": ("lifestyle_services", "personal_or_beauty_service"),
         "dressmaker": ("lifestyle_services", "personal_or_beauty_service"),
         "shoemaker": ("lifestyle_services", "personal_or_beauty_service")}
HEALTHCARE = {"hospital": ("health_care", "hospital"), "pharmacy": ("shopping", "specialty_store")}
LEISURE = {
    "fitness_centre": ("sports_and_recreation", "sport_or_fitness_facility"),
    "sports_centre": ("sports_and_recreation", "sport_or_fitness_facility"),
    "sports_hall": ("sports_and_recreation", "sport_or_fitness_facility"),
    "dance": ("sports_and_recreation", "sport_or_fitness_facility"),
    "bowling_alley": ("arts_and_entertainment", "gaming_venue"),
    "escape_game": ("arts_and_entertainment", "gaming_venue"),
    "amusement_arcade": ("arts_and_entertainment", "gaming_venue"),
    "adult_gaming_centre": ("arts_and_entertainment", "gaming_venue"),
    "sauna": ("lifestyle_services", "wellness_service"),
    "tanning_salon": ("lifestyle_services", "personal_or_beauty_service"),
}
TOURISM = {
    "hotel": ("lodging", "hotel"), "motel": ("lodging", "hotel"), "hostel": ("lodging", "hostel"),
    "guest_house": ("lodging", "bed_and_breakfast"), "apartment": ("lodging", "service_apartment"),
    "museum": ("arts_and_entertainment", "museum"), "gallery": ("arts_and_entertainment", "arts_and_crafts_space"),
}


def classify(tags):
    """OSM tags -> (osm_tag, level 1, level 2), or None for features that are not establishments."""
    a = tags.get("amenity")
    if a in AMENITY:
        if a == "parking" and not tags.get("name"):
            return None                     # unnamed car parks are not establishments
        return (f"amenity={a}",) + AMENITY[a]
    s = tags.get("shop")
    if s and s not in SHOP_SKIP:
        return (f"shop={s}",) + SHOP.get(s, ("shopping", "specialty_store"))
    o = tags.get("office")
    if o:
        return (f"office={o}",) + OFFICE.get(o, ("services_and_business", "professional_service"))
    c = tags.get("craft")
    if c:
        return (f"craft={c}",) + CRAFT.get(c, ("services_and_business", "home_service"))
    h = tags.get("healthcare")
    if h:
        return (f"healthcare={h}",) + HEALTHCARE.get(h, ("health_care", "outpatient_care_facility"))
    le = tags.get("leisure")
    if le in LEISURE:
        return (f"leisure={le}",) + LEISURE[le]
    t = tags.get("tourism")
    if t in TOURISM:
        return (f"tourism={t}",) + TOURISM[t]
    return None


def overpass_query(b):
    """b = (west, south, east, north)."""
    box = f"{b[1]},{b[0]},{b[3]},{b[2]}"
    am = "|".join(AMENITY)
    le = "|".join(LEISURE)
    tu = "|".join(TOURISM)
    return (f'[out:json][timeout:160][maxsize:536870912];('
            f'nwr["shop"]({box});nwr["office"]({box});nwr["craft"]({box});nwr["healthcare"]({box});'
            f'nwr["amenity"~"^({am})$"]({box});nwr["leisure"~"^({le})$"]({box});'
            f'nwr["tourism"~"^({tu})$"]({box}););out tags center;')


def fetch(query, tries=1, timeout=170):
    data = urllib.parse.urlencode({"data": query}).encode()
    last = None
    for k in range(tries):
        url = OVERPASS[k % len(OVERPASS)]
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:                     # rate limit, timeout: retry later
            last = e
    raise RuntimeError(f"overpass failed: {type(last).__name__}: {last}")


def ohsome_filter():
    """The same features as overpass_query, in the ohsome filter language."""
    return (f"shop=* or office=* or craft=* or healthcare=* or amenity in ({', '.join(AMENITY)}) "
            f"or leisure in ({', '.join(LEISURE)}) or tourism in ({', '.join(TOURISM)})")


def fetch_ohsome(b, timeout, when=OSM_TIME):
    """Features in box b at time 'when' from the ohsome API, as Overpass-style elements
    (type, id, tags, and lon/lat for nodes or 'center' for ways and relations: the centre of the
    bounding box, as Overpass 'out center'). Geometries are not clipped to the box, so a feature
    that crosses tiles gets the same centre in each."""
    data = urllib.parse.urlencode({"bboxes": ",".join(f"{v:.7f}" for v in b), "filter": ohsome_filter(),
                                   "properties": "tags,metadata", "clipGeometry": "false",
                                   "time": when}).encode()
    req = urllib.request.Request(OHSOME, data=data, headers={"User-Agent": UA, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", "replace")[:300].replace("\n", " ")
        raise RuntimeError(f"ohsome HTTP {e.code}: {msg}")
    out = []
    for f in d.get("features", []):
        p = f["properties"]
        typ, oid = p["@osmId"].split("/")
        xy = np.array(_coords(f["geometry"]["coordinates"]), dtype=float).reshape(-1, 2)
        cx, cy = (xy[:, 0].min() + xy[:, 0].max()) / 2, (xy[:, 1].min() + xy[:, 1].max()) / 2
        e = {"type": typ, "id": int(oid), "tags": {k: v for k, v in p.items() if not k.startswith("@")},
             "timestamp": p.get("@lastEdit")}
        if typ == "node":
            e["lon"], e["lat"] = cx, cy
        else:
            e["center"] = {"lon": cx, "lat": cy}
        out.append(e)
    return out


def _coords(c):
    """Flatten nested GeoJSON coordinates into [x, y, x, y, ...]."""
    if len(c) and isinstance(c[0], (int, float)):
        return list(c[:2])
    return [v for s in c for v in _coords(s)]


def tile_file(out_dir, b, source="overpass"):
    key = "_".join(f"{v:.5f}" for v in b)
    return os.path.join(out_dir, "_tiles" if source == "overpass" else f"_tiles_{source}", f"tile_{key}.json.gz")


def fetch_tile(out_dir, b, timeout, a):
    """One tile (west, south, east, north), cached on disk so that downloads resume."""
    p = tile_file(out_dir, b, a.source)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if a.source == "ohsome":
        res = fetch_ohsome(b, timeout, a.osm_time)
    else:
        res = fetch(overpass_query(b), tries=1, timeout=timeout).get("elements", [])
    with gzip.open(p + ".tmp", "wt", encoding="utf-8") as f:
        json.dump(res, f)
    os.replace(p + ".tmp", p)
    return len(res)


def quadrants(b):
    mx, my = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return [(b[0], b[1], mx, my), (mx, b[1], b[2], my), (b[0], my, mx, b[3]), (mx, my, b[2], b[3])]


def city_bbox(input_v2, city):
    return json.load(open(os.path.join(input_v2, city, "download_info.json"), encoding="utf-8"))["bbox"]


def download(city, a):
    out_dir = os.path.join(a.input_osm, city)
    raw = os.path.join(out_dir, f"{city}_osm.json.gz")
    os.makedirs(out_dir, exist_ok=True)
    if not os.path.exists(raw) or a.overwrite:
        from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
        b = city_bbox(a.input_v2, city)
        man = os.path.join(os.path.dirname(tile_file(out_dir, b, a.source)), "manifest.json")
        if os.path.exists(man):
            tiles = [tuple(t) for t in json.load(open(man, encoding="utf-8"))]
        else:
            nx_, ny_ = int(np.ceil((b[2] - b[0]) / a.tile)), int(np.ceil((b[3] - b[1]) / a.tile))
            xs, ys = np.linspace(b[0], b[2], nx_ + 1), np.linspace(b[1], b[3], ny_ + 1)
            tiles = [(xs[i], ys[j], xs[i + 1], ys[j + 1]) for i in range(nx_) for j in range(ny_)]
            os.makedirs(os.path.dirname(man), exist_ok=True)
            json.dump(tiles, open(man, "w", encoding="utf-8"))
        todo = [t for t in tiles if not os.path.exists(tile_file(out_dir, t, a.source))]
        req_timeout = 590 if a.source == "ohsome" else 170       # server-side limits: 600 s and 160 s
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            running = {}
            while todo or running:
                left = a.deadline - time.time()
                while todo and len(running) < a.workers and left > 60:
                    t = todo.pop(0)
                    running[ex.submit(fetch_tile, out_dir, t, min(req_timeout, left - 5), a)] = t
                    time.sleep(2)
                if not running:
                    break
                done, _ = wait(list(running), timeout=max(1, left), return_when=FIRST_COMPLETED)
                if not done:
                    break
                for f in done:
                    t = running.pop(f)
                    try:
                        n_el = f.result()
                        print(f"    tile {t[0]:.3f},{t[1]:.3f}: {n_el} elements", flush=True)
                    except Exception as e:
                        m = str(e).lower()
                        heavy = any(k in m for k in ("504", "413", "timed out", "timeout", "too large"))
                        if heavy and (t[2] - t[0]) > a.min_tile:     # too heavy: split into quadrants
                            q = quadrants(t)
                            tiles = [x for x in tiles if x != t] + q
                            json.dump(tiles, open(man, "w", encoding="utf-8"))
                            todo += q
                            print(f"    tile {t[0]:.3f},{t[1]:.3f} too heavy, split in four", flush=True)
                        else:
                            todo.append(t)
                            print(f"    tile {t[0]:.3f},{t[1]:.3f} failed ({e}); retry later", flush=True)
                            time.sleep(10)
        missing = [t for t in tiles if not os.path.exists(tile_file(out_dir, t, a.source))]
        if missing:
            print(f"  {city}: {len(tiles) - len(missing)}/{len(tiles)} tiles done; run again to continue", flush=True)
            return False
        seen, elements = set(), []
        for t in tiles:
            for e in json.load(gzip.open(tile_file(out_dir, t, a.source), "rt", encoding="utf-8")):
                k = (e["type"], e["id"])
                if k not in seen:
                    seen.add(k)
                    elements.append(e)
        src = {"source": "ohsome API (HeiGIT), elements/bbox", "osm_time": a.osm_time} if a.source == "ohsome" \
            else {"source": "Overpass API", "downloaded": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        with gzip.open(raw, "wt", encoding="utf-8") as f:
            json.dump({"elements": elements, "bbox": b, "tiles": len(tiles), **src}, f)
        print(f"  {city}: {len(elements)} OSM elements from {len(tiles)} tiles ({src['source']})", flush=True)
    res = json.load(gzip.open(raw, "rt", encoding="utf-8"))
    rows = []
    for e in res.get("elements", []):
        tags = e.get("tags", {})
        c = classify(tags)
        if c is None:
            continue
        lon, lat = (e.get("lon"), e.get("lat")) if e["type"] == "node" else \
            (e.get("center", {}).get("lon"), e.get("center", {}).get("lat"))
        if lon is None or lat is None:
            continue
        rows.append((f"{e['type'][0]}{e['id']}", lon, lat, c[0], c[1], c[2], tags.get("name")))
    import geopandas as gpd
    D = pd.DataFrame(rows, columns=["id", "lon", "lat", "osm_tag", "l1", "l2", "name"])
    D["confidence"] = 1.0
    D["taxonomy"] = [{"primary": t, "hierarchy": [l1, l2]} for t, l1, l2 in zip(D.osm_tag, D.l1, D.l2)]
    G = gpd.GeoDataFrame(D, geometry=gpd.points_from_xy(D.lon, D.lat), crs=4326)
    G.to_parquet(os.path.join(out_dir, f"{city}_place.geoparquet"), index=False)
    unmatched_shop = (D.osm_tag.str.startswith("shop=") & ~D.osm_tag.str[5:].isin(SHOP)).mean()
    print(f"  {city}: {len(D)} POIs kept; level 1: "
          + ", ".join(f"{k} {v}" for k, v in D.l1.value_counts().items())
          + f"; shop values sent to specialty_store by default: {unmatched_shop:.1%} of POIs", flush=True)
    return True


def build(city, a):
    """Chains of OSM POIs on the city's Overture street segments, as s01 (main configuration)."""
    import geopandas as gpd
    import s01_build_chains as r01
    places = gpd.read_parquet(os.path.join(a.input_osm, city, f"{city}_place.geoparquet"))
    segs = r01._read_geo(r01._first_existing(
        os.path.join(a.input_v2, city, f"{city}_segments_clipped.geoparquet"),
        os.path.join(a.input_v2, city, f"{city}_segments_slim.parquet")))
    if segs.crs is None:
        segs = segs.set_crs(4326)
    utm = segs.to_crs(4326).estimate_utm_crs()
    places, segs = places.to_crs(utm), segs.to_crs(utm)
    cfg = r01.CONFIGS["main"]
    pois, chains, seg_tab, log = r01.build_chains(places, segs, cfg, {})
    out = os.path.join(a.chains_osm, cfg.name, city)
    os.makedirs(out, exist_ok=True)
    pois.to_parquet(os.path.join(out, f"{city}_pois.parquet"), index=False)
    chains.to_parquet(os.path.join(out, f"{city}_chains.parquet"), index=False)
    seg_tab.to_parquet(os.path.join(out, f"{city}_segments.parquet"), index=False)
    log.update({"city": city, "source": "OpenStreetMap (Overpass)", "crs": utm.to_string()})
    json.dump(log, open(os.path.join(out, f"{city}_build_log.json"), "w", encoding="utf-8"), indent=2, default=str)
    print(f"  {city}: {log['poi_assigned']}/{log['poi_after_stack_filter']} OSM POIs assigned, "
          f"{log['chains_nonempty']} chains ({log['chains_n_ge3']} with >= 3 POIs)", flush=True)


# ----------------------------------------------------------------------------- coverage
def letter_of(l1):
    from s12_beyond_pairs import L1_LETTER, LETTERS
    return pd.Series(l1).map(L1_LETTER).fillna(5).astype(int).map(lambda k: LETTERS[k]).values


def grid(city, a, cell=500.0):
    """POIs per cell, Overture vs OSM; both read as s01 reads them (status, category, stacks)."""
    import geopandas as gpd
    import s01_build_chains as r01
    b = city_bbox(a.input_v2, city)
    ov = r01._read_geo(os.path.join(a.input_v2, city, f"{city}_place.geoparquet"))
    cats, _ = r01.extract_categories(ov, {})
    ov = gpd.GeoDataFrame(cats, geometry=ov.geometry, crs=ov.crs or 4326)
    ov = ov[ov.l2.notna() & ov.geometry.geom_type.eq("Point")]
    osm = gpd.read_parquet(os.path.join(a.input_osm, city, f"{city}_place.geoparquet"))
    utm = gpd.GeoSeries.from_xy([b[0], b[2]], [b[1], b[3]], crs=4326).estimate_utm_crs()
    rows = []
    for name, g in (("overture", ov), ("osm", osm)):
        g = g.to_crs(utm)
        x, y = g.geometry.x.values, g.geometry.y.values
        rows.append(pd.DataFrame({"source": name, "cx": np.floor(x / cell).astype(int),
                                  "cy": np.floor(y / cell).astype(int), "letter": letter_of(g.l1.values)}))
    P = pd.concat(rows, ignore_index=True)
    T = P.groupby(["cx", "cy", "letter", "source"]).size().unstack("source", fill_value=0).reset_index()
    os.makedirs(a.osm_out, exist_ok=True)
    T.to_csv(os.path.join(a.osm_out, f"{city}_grid.csv"), index=False)
    C = T.groupby(["cx", "cy"])[["overture", "osm"]].sum()
    C = C[(C.overture > 0) | (C.osm > 0)]
    rho = C.overture.rank().corr(C.osm.rank())
    print(f"  {city}: cells {len(C)}, Overture {int(C.overture.sum())}, OSM {int(C.osm.sum())}, "
          f"Spearman of cell counts {rho:.2f}", flush=True)


# ----------------------------------------------------------------------------- comparison
def run_paths(base, suffix="", tag="R3"):
    """Per-city output folders of s04, s13, s12, s10 and s11 for one run (main analysis: suffix '',
    tag 'R3'; OSM: suffix '_osm')."""
    return {"sequence": os.path.join(base, f"sequence{suffix}", "main", tag),
            "grammar": os.path.join(base, f"grammar{suffix}", tag),
            "phrases": os.path.join(base, f"phrases{suffix}", tag),
            "local_diversity": os.path.join(base, f"local_diversity{suffix}", tag),
            "linkers": os.path.join(base, f"linkers{suffix}", tag)}


def per_city_measures(a, src):
    """Key measures for one source ('overture' or 'osm'), one row per city."""
    return city_measures(a.cities, run_paths(a.base, "" if src == "overture" else "_osm"), src)


def city_measures(cities, paths, label):
    """Key measures from the per-city outputs in the folders 'paths' (see run_paths), one row per city."""
    from s11_linkers import GROUPS as LG
    from s12_beyond_pairs import LETTERS
    rows = []
    for city in cities:
        r = {"city": city, "source": label}
        p = os.path.join(paths["sequence"], city, "summary.json")
        if os.path.exists(p):
            s = json.load(open(p, encoding="utf-8"))
            r["sites"] = s.get("sites")
            r["like_l2_next_door"] = s["l2_same_obs"] / s["l2_same_N2"] if s.get("l2_same_N2") else np.nan
            r["like_l1_next_door"] = s["l1_same_obs"] / s["l1_same_N2"] if s.get("l1_same_N2") else np.nan
            I, I1, I2 = s.get("l2_I"), s.get("l2_I_N1"), s.get("l2_I_N2")
            r["order_share_info"] = (I - I2) / (I - I1) if None not in (I, I1, I2) and I > I1 else np.nan
        p = os.path.join(paths["grammar"], city, "pairs_letters6.csv")
        if os.path.exists(p):
            P = pd.read_csv(p)
            for A in LETTERS:
                d = P[(P.a == A) & (P.b == A)]
                if len(d) and d.E2.iloc[0] > 0:
                    r[f"self_{A}"] = d.O.iloc[0] / d.E2.iloc[0]
            for A, B in (("B", "F"), ("C", "F")):
                d = P[((P.a == A) & (P.b == B)) | ((P.a == B) & (P.b == A))]
                if len(d) and d.E2.sum() > 0:
                    r[f"pair_{A}{B}"] = d.O.sum() / d.E2.sum()
        p = os.path.join(paths["phrases"], city, "words.csv")
        if os.path.exists(p):
            W = pd.read_csv(p)
            W = W[W.word.str.count("-") >= 2]
            fam = W.word.map(word_family)
            g = W.assign(fam=fam).groupby("fam")[["obs", "N3"]].sum()
            for f, name in (("return", "inserts_vs_N3"), ("alternation", "interleave_vs_N3"),
                            ("clean switch", "handover_vs_N3")):
                if f in g.index and g.loc[f, "N3"] > 0:
                    r[name] = g.loc[f, "obs"] / g.loc[f, "N3"]
        p = os.path.join(paths["phrases"], city, "runs.csv")
        if os.path.exists(p):
            R = pd.read_csv(p)
            for L in (4, 5):
                d = R[R.length >= L]
                if d.N3.sum() > 0:
                    r[f"runs_ge{L}_vs_N3"] = d.obs.sum() / d.N3.sum()
        p = os.path.join(paths["phrases"], city, "j2.csv")
        if os.path.exists(p):
            J = pd.read_csv(p)
            d = J[J.level == "letters6"]
            if len(d) and d.J2_N3.iloc[0] > 0:
                r["j2_vs_N3"] = d.J2_obs.iloc[0] / d.J2_N3.iloc[0]
        p = os.path.join(paths["local_diversity"], city, "local_diversity.csv")
        if os.path.exists(p):
            L_ = pd.read_csv(p)
            d = L_[(L_.level == "l2") & (L_["sample"] == "common") & (L_.r == 5)]
            if len(d):
                r["local_div5_vs_N2"] = d.D_obs.iloc[0] / d.D_N2.iloc[0]
        p = os.path.join(paths["linkers"], city, "linkers.csv")
        if os.path.exists(p):
            K = pd.read_csv(p)
            gmap = {l: g for g, ls in LG.items() for l in ls}
            K["group"] = K.label.map(gmap)
            for g in ("personal services", "small public services", "everyday commerce", "original catalysts"):
                d = K[K.group == g]
                if d.joins_N2.sum() >= 20:
                    r[f"between_{g.replace(' ', '_')}"] = d.joins.sum() / d.joins_N2.sum()
        rows.append(r)
    return pd.DataFrame(rows)


def word_family(w):
    s_ = w.split("-")
    if len(s_) == 3:
        return "return" if s_[0] == s_[2] and s_[0] != s_[1] else "other"
    if len(s_) != 4:
        return "other"
    a, b, c, d = s_
    if a == c and b == d and a != b:
        return "alternation"
    if a == b and c == d and a != c:
        return "clean switch"
    return "other"


EXPECT = {  # measure -> direction of the rule in the main analysis (+1: above the null, -1: below)
    "like_l2_next_door": 1, "like_l1_next_door": 1, "order_share_info": 0,
    "self_F": 1, "self_S": 1, "self_B": 1, "self_P": 1, "self_C": 1, "self_O": 1,
    "pair_BF": -1, "pair_CF": -1, "interleave_vs_N3": 1, "handover_vs_N3": -1, "inserts_vs_N3": 1,
    "runs_ge4_vs_N3": 1, "runs_ge5_vs_N3": 1, "j2_vs_N3": 1, "local_div5_vs_N2": -1,
    "between_personal_services": 1, "between_small_public_services": 1, "between_everyday_commerce": -1,
    "between_original_catalysts": -1,
}


def compare(a):
    A = per_city_measures(a, "overture")
    B = per_city_measures(a, "osm")
    os.makedirs(a.osm_out, exist_ok=True)
    M = pd.concat([A, B], ignore_index=True)
    M.to_csv(os.path.join(a.osm_out, "_comparison.csv"), index=False)
    lines = [f"OSM replication: {len(a.cities)} cities ({', '.join(a.cities)}); POIs from OpenStreetMap on the "
             "same Overture streets; same sites (R = 3 m), nulls and measures as the main analysis.",
             "measure: Overture median | OSM median | cities where OSM is on the side of the rule (or, for the "
             "order share, the Overture value) | Spearman of the city values"]
    for m, sign in EXPECT.items():
        if m not in M:
            continue
        x = A.set_index("city")[m] if m in A else pd.Series(dtype=float)
        y = B.set_index("city")[m] if m in B else pd.Series(dtype=float)
        j = pd.concat([x.rename("ov"), y.rename("osm")], axis=1).dropna()
        if not len(j):
            continue
        if sign:
            side = int(((j.osm - 1) * sign > 0).sum())
            ss = f"{side}/{len(j)} on the side of the rule"
        else:
            ss = "n/a"
        rho = j.ov.rank().corr(j.osm.rank()) if len(j) > 2 else np.nan
        lines.append(f"  {m}: {j.ov.median():.3f} | {j.osm.median():.3f} | {ss} | rho {rho:.2f}")
    G = []
    for c in a.cities:
        p = os.path.join(a.osm_out, f"{c}_grid.csv")
        if os.path.exists(p):
            T = pd.read_csv(p)
            C = T.groupby(["cx", "cy"])[["overture", "osm"]].sum()
            C = C[(C.overture > 0) | (C.osm > 0)]
            sh = T.groupby("letter")[["overture", "osm"]].sum()
            sh = sh / sh.sum()
            G.append(f"  {c}: Overture {int(C.overture.sum())}, OSM {int(C.osm.sum())} POIs; Spearman of 500 m cell "
                     f"counts {C.overture.rank().corr(C.osm.rank()):.2f}; letter shares Overture/OSM "
                     + ", ".join(f"{k} {sh.loc[k, 'overture']:.2f}/{sh.loc[k, 'osm']:.2f}" for k in sh.index))
    if G:
        lines += ["coverage:"] + G
    rep = "\n".join(lines)
    open(os.path.join(a.osm_out, "_report.txt"), "w", encoding="utf-8").write(rep)
    print(rep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cities", nargs="*")
    ap.add_argument("--all", action="store_true", help="the six default cities")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--input-v2", dest="input_v2", default="data/input/city_v2")
    ap.add_argument("--input-osm", dest="input_osm", default="data/input/city_osm")
    ap.add_argument("--chains-osm", dest="chains_osm", default="data/output/revision/chains_osm")
    ap.add_argument("--base", default="data/output/revision")
    ap.add_argument("--osm-out", dest="osm_out", default="data/output/revision/osm")
    ap.add_argument("--source", choices=["ohsome", "overpass"], default="ohsome",
                    help="ohsome: fixed snapshot (--osm-time); overpass: live data")
    ap.add_argument("--osm-time", dest="osm_time", default=OSM_TIME, help="OSM snapshot for --source ohsome")
    ap.add_argument("--tile", type=float, default=0.08, help="starting tile size, degrees")
    ap.add_argument("--min-tile", dest="min_tile", type=float, default=0.012,
                    help="heavy tiles are split in four down to this size")
    ap.add_argument("--workers", type=int, default=2, help="parallel requests")
    ap.add_argument("--time-limit", dest="time_limit", type=float, default=None,
                    help="stop starting new tiles after this many seconds (downloads resume)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    a.cities = a.cities or (CITIES if a.all or a.compare else [])
    a.deadline = time.time() + (a.time_limit or 1e9)
    if not a.cities:
        sys.exit("Give city names or --all")
    for step, fn in (("download", download), ("build", build), ("grid", grid)):
        if getattr(a, step):
            print(f"{step}:", flush=True)
            for c in a.cities:
                if a.deadline - time.time() < 60:
                    print("  time limit reached; run again to continue", flush=True)
                    break
                try:
                    fn(c, a)
                except Exception as e:
                    print(f"  FAILED {c}: {type(e).__name__}: {e}", flush=True)
    if a.compare:
        compare(a)


if __name__ == "__main__":
    main()
