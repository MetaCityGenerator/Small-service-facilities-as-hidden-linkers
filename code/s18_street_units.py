"""
Step s18 - do street sequences stop where a segment ends?

A 'street' in the main analysis is one Overture road segment. Most segment ends are junctions
(median 92% of ends, s06), but some are pseudo-nodes where the road simply continues (two
segment ends and no other road meet), and at a junction a street may continue straight on.

A. Joints (--joints). Wherever segment ends meet at a connector, the end sites of the two
   segments face each other across it (on each segment, the site closest to the connector;
   both segments with >= 2 sites, neither cut by the city boundary). Pair types:
     pseudo   no junction: two segment ends and no other road meet (the road continues)
     through  a junction (>= 3 road arms, s06 classes) and the two segments continue each
              other: mutual best fit of direction, deflection < 30 degrees (strokes; Thomson &
              Richardson 1999)
     turn     a junction, any other pair of arms (around the corner)
   Same label across the connector (level 2, level 1, six letters), observed vs the
   expectation when each of the two segments keeps its composition and its order is random
   (N2 on both segments: sum_c p_s(c) p_t(c), exact), by the gap between the two sites
   (along the two segments, through the connector). Benchmarks:
     within   neighbouring sites inside one segment, observed vs N2, by the same gaps
     far      the near end site of one segment with the far end site of the other (same two
              compositions, same expectation, but not next to each other)
   E2/E1 compares the two segments' compositions with the city's (aggregation across the
   joint). Six-letter pairs across junctions vs inside segments give the grammar at the joint.

B. Street units (--build). Site-level chains in which consecutive segments are joined, so the
   analysis scripts can run, unchanged, on longer streets made of exactly the same sites:
     j2j     segments joined across pseudo-nodes: a street runs from junction to junction
             (the definition used in the original manuscript)
     stroke  also joined straight on through junctions (the 'through' pairs of A)
     seg     no joins (a check: must reproduce the main run)
   Every site becomes one record (label = the site's level-2 category, l1 its domain; position
   = the site's position along the joined street, segments laid end to end in travel
   direction), so the scripts run with --R 0 (each record is one site).
   Output: <chains>/sites_<unit>/<city>/<city>_pois.parquet, _chains.parquet, _build_log.json.

Per city (A): <out>/<city>/bands.csv (pair type x gap band x level: n, O, E, E1),
              letters6.csv (pair type x letter pair: O, E), summary.json
Aggregate:    <out>/_joints_bands.csv, _joints_letters6.csv, _report.txt
Compare (B):  <out>/_units_comparison.csv, _units_report.txt (key measures, main vs units)

Usage (from the repository root)
  python code/s18_street_units.py --all --joints --build [--time-limit 150]
  python code/s18_street_units.py --aggregate
  python code/s04_sequence.py --all --config sites_j2j --R 0      (and sites_stroke)
  python code/s10_local_diversity.py --all --config sites_j2j --R 0 --out data/output/revision/local_diversity_j2j
  python code/s11_linkers.py --all --config sites_j2j --R 0 --out data/output/revision/linkers_j2j
  python code/s12_beyond_pairs.py --all --config sites_j2j --R 0 --out data/output/revision/phrases_j2j
  python code/s13_pair_rules.py --all --config sites_j2j --R 0 --out data/output/revision/grammar_j2j
  python code/s18_street_units.py --compare
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seqlib as sq  # noqa: E402
from regions import REGION  # noqa: E402
from s06_junctions import STREET_CLASSES  # noqa: E402
from s12_beyond_pairs import L1_LETTER, LETTERS  # noqa: E402

BANDS = [(0, 10), (10, 20), (20, 40), (40, 80), (80, np.inf)]
TYPES = ["pseudo", "through", "turn"]
UNIT_JOINS = {"seg": (), "j2j": ("pseudo",), "stroke": ("pseudo", "through")}
LEVELS = ["l2", "l1", "letter"]


# ----------------------------------------------------------------------------- segments and joints
def segment_table(seg_path):
    """Street-class segments (s06 classes) of the raw Overture file: id, normalised primary name,
    length in metres, direction into the segment at both ends; and the segment ends at connectors
    with the number of road arms meeting there (a connector inside a segment counts two)."""
    import geopandas as gpd
    import shapely
    t = pq.read_table(seg_path, columns=["id", "class", "names", "connectors", "geometry"])
    t = t.filter(pc.is_in(t["class"], value_set=pa.array(STREET_CLASSES)))
    ids = t.column("id").to_numpy(zero_copy_only=False)
    nm = pc.struct_field(t.column("names"), "primary").to_numpy(zero_copy_only=False)
    nm = np.array([v.strip().lower() if isinstance(v, str) and v.strip() else None for v in nm], dtype=object)
    g = gpd.GeoSeries.from_wkb(t.column("geometry").to_numpy(zero_copy_only=False), crs=4326)
    g = g.to_crs(g.estimate_utm_crs())
    arr = np.asarray(g.values)
    L = shapely.length(arr)
    d = np.minimum(10.0, L / 2)

    def xy(p):
        return np.c_[shapely.get_x(p), shapely.get_y(p)]
    u0 = xy(shapely.line_interpolate_point(arr, d)) - xy(shapely.get_point(arr, 0))
    u1 = xy(shapely.line_interpolate_point(arr, L - d)) - xy(shapely.get_point(arr, -1))
    for u in (u0, u1):
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
    seg = pd.DataFrame({"id": ids, "cls": t.column("class").to_numpy(zero_copy_only=False), "name": nm,
                        "L_raw": L})
    lst = t.column("connectors").combine_chunks()
    flat = lst.flatten()
    cn = pd.DataFrame({"seg": pc.list_parent_indices(lst).to_numpy(),
                       "conn": flat.field("connector_id").to_numpy(zero_copy_only=False),
                       "at": flat.field("at").to_numpy(zero_copy_only=False)})
    interior = (cn["at"] > 1e-6) & (cn["at"] < 1 - 1e-6)
    cn["arms"] = np.where(interior, 2, 1)
    deg = cn.groupby("conn").arms.sum()
    ends = cn[~interior].copy()
    ends["end"] = (ends["at"] > 0.5).astype(np.int64)
    ends["deg"] = ends.conn.map(deg).values
    ends = ends.drop_duplicates(["seg", "end"])[["seg", "end", "conn", "deg"]].reset_index(drop=True)
    return seg, ends, u0, u1


def end_pairs(seg, ends, u0, u1, max_deflect):
    """Unordered pairs of segment ends that meet at a connector, with their type."""
    E = ends[ends.deg >= 2]
    P = E.merge(E, on="conn", suffixes=("_a", "_b"))
    P = P[P.seg_a.values != P.seg_b.values].reset_index(drop=True)
    sa, sb, ea, eb = P.seg_a.values, P.seg_b.values, P.end_a.values, P.end_b.values
    ua = np.where((ea == 0)[:, None], u0[sa], u1[sa])
    ub = np.where((eb == 0)[:, None], u0[sb], u1[sb])
    P["defl"] = np.degrees(np.arccos(np.clip(-(ua * ub).sum(1), -1, 1)))   # 0 = straight on
    P["ka"], P["kb"] = sa * 2 + ea, sb * 2 + eb
    best = P.sort_values(["defl", "kb"], na_position="last").drop_duplicates("ka").set_index("ka").kb
    mutual = (P.ka.map(best).values == P.kb.values) & (P.kb.map(best).values == P.ka.values)
    P["type"] = np.where(P.deg_a.values == 2, "pseudo",
                         np.where(mutual & (P.defl.values < max_deflect), "through", "turn"))
    na, nb = seg.name.values[sa], seg.name.values[sb]
    P["same_name"] = np.array([x is not None and x == y for x, y in zip(na, nb)])
    P["named"] = np.array([x is not None and y is not None for x, y in zip(na, nb)])
    P = P[P.seg_a < P.seg_b].reset_index(drop=True)
    return P[["conn", "deg_a", "seg_a", "end_a", "seg_b", "end_b", "defl", "type", "same_name", "named"]] \
        .rename(columns={"deg_a": "deg"})


# ----------------------------------------------------------------------------- sites
def city_sites(a, city, seg):
    """Sites of the main analysis (s01 main chains, R m merging) with their segment's raw index."""
    po = sq.load_pois(os.path.join(a.chains, a.config), city)
    _, S = sq.make_sites(po, a.R)
    S["letter"] = S.l1.map(L1_LETTER).fillna(5).astype(np.int64).values
    S["L"] = S.cid.map(po.groupby("cid").street_length_m.first()).values
    S["seg"] = S.street_id.map(pd.Series(np.arange(len(seg)), index=seg.id.values)).values
    return S


def first_last(cid):
    start = np.r_[0, np.flatnonzero(cid[1:] != cid[:-1]) + 1]
    stop = np.r_[start[1:], len(cid)] - 1
    return start, stop


def composition(lab, cid, K):
    """Share of each label on every street (dense, streets x K)."""
    n_s = np.bincount(cid).astype(float)
    C = np.zeros((len(n_s), K), np.float64)
    np.add.at(C, (cid, lab), 1.0)
    return C / np.maximum(n_s, 1)[:, None], C


# ----------------------------------------------------------------------------- A. joints
def band_index(gap):
    lo = np.array([b[0] for b in BANDS])
    return np.searchsorted(lo, gap, side="right") - 1


def joints_city(city, a, seg, ends, P, S):
    t0 = time.time()
    cid = S.cid.values
    start, stop = first_last(cid)
    n_s = stop - start + 1
    # segment-level table indexed by cid
    G = pd.DataFrame({"seg": S.seg.values[start], "n": n_s, "first": start, "last": stop,
                      "x_first": S.x.values[start], "x_last": S.x.values[stop], "L": S.L.values[start]})
    G["L_raw"] = seg.L_raw.values[G.seg.fillna(0).astype(int).values]
    G["clipped"] = G.seg.isna() | (np.abs(G.L - G.L_raw) > np.maximum(1.0, 0.01 * G.L_raw))
    cid_of_seg = pd.Series(np.arange(len(G)), index=G.seg.fillna(-1).astype(int).values)
    cid_of_seg = cid_of_seg[cid_of_seg.index >= 0]
    labs = {"l2": sq.codes(S.l2.values)[0], "l1": sq.codes(S.l1.values)[0], "letter": S.letter.values}
    K = {k: int(v.max()) + 1 for k, v in labs.items()}
    comp = {k: composition(v, cid, K[k]) for k, v in labs.items()}
    city_share = {k: np.bincount(v, minlength=K[k]) / len(v) for k, v in labs.items()}
    e1 = {k: float((p ** 2).sum()) for k, p in city_share.items()}

    # pairs of segments with >= 2 sites each, neither clipped
    Q = P.copy()
    Q["ca"] = Q.seg_a.map(cid_of_seg).values
    Q["cb"] = Q.seg_b.map(cid_of_seg).values
    Q = Q.dropna(subset=["ca", "cb"])
    Q["ca"], Q["cb"] = Q.ca.astype(int), Q.cb.astype(int)
    ok = (G.n.values[Q.ca] >= 2) & (G.n.values[Q.cb] >= 2) & ~G.clipped.values[Q.ca] & ~G.clipped.values[Q.cb]
    Q = Q[ok].reset_index(drop=True)
    ca, cb, ea, eb = Q.ca.values, Q.cb.values, Q.end_a.values, Q.end_b.values
    near_a = np.where(ea == 0, G["first"].values[ca], G["last"].values[ca])
    near_b = np.where(eb == 0, G["first"].values[cb], G["last"].values[cb])
    far_a = np.where(ea == 0, G["last"].values[ca], G["first"].values[ca])
    far_b = np.where(eb == 0, G["last"].values[cb], G["first"].values[cb])
    d_a = np.where(ea == 0, G.x_first.values[ca], G.L.values[ca] - G.x_last.values[ca])
    d_b = np.where(eb == 0, G.x_first.values[cb], G.L.values[cb] - G.x_last.values[cb])
    Q["gap"] = np.maximum(d_a, 0) + np.maximum(d_b, 0)
    Q["band"] = band_index(Q.gap.values)

    rows, let_rows = [], []
    for lev in LEVELS:
        lab = labs[lev]
        Pi = comp[lev][0]
        e = (Pi[ca] * Pi[cb]).sum(1)                                  # N2 on both segments
        o_near = (lab[near_a] == lab[near_b]).astype(float)
        o_far = (lab[near_a] == lab[far_b]).astype(float) + (lab[far_a] == lab[near_b]).astype(float)
        for typ in TYPES + ["through_samename"]:
            m = (Q.type.values == typ) if typ in TYPES else ((Q.type.values == "through") & Q.same_name.values)
            for b in range(len(BANDS)):
                mb = m & (Q.band.values == b)
                rows.append(dict(type=typ, band=b, level=lev, n=int(mb.sum()), O=o_near[mb].sum(), E=e[mb].sum(),
                                 E1=e1[lev] * mb.sum()))
            rows.append(dict(type=typ, band=-1, level=lev, n=int(m.sum()), O=o_near[m].sum(), E=e[m].sum(),
                             E1=e1[lev] * m.sum()))
            rows.append(dict(type=typ + "_far", band=-1, level=lev, n=int(2 * m.sum()), O=o_far[m].sum(),
                             E=2 * e[m].sum(), E1=2 * e1[lev] * m.sum()))
        # inside segments: neighbouring sites, exact N2 expectation of a same-label pair
        Ccnt = comp[lev][1]
        q = ((Ccnt * (Ccnt - 1)).sum(1) / np.maximum(n_s * (n_s - 1), 1))
        inn = cid[1:] == cid[:-1]
        gap = (S.x.values[1:] - S.x.values[:-1])[inn]
        same = (lab[1:] == lab[:-1])[inn].astype(float)
        qi = q[cid[1:][inn]]
        bi = band_index(gap)
        for b in range(len(BANDS)):
            mb = bi == b
            rows.append(dict(type="within", band=b, level=lev, n=int(mb.sum()), O=same[mb].sum(), E=qi[mb].sum(),
                             E1=e1[lev] * mb.sum()))
        rows.append(dict(type="within", band=-1, level=lev, n=int(inn.sum()), O=same.sum(), E=qi.sum(),
                         E1=e1[lev] * inn.sum()))
        if lev == "letter":                                           # the six-letter grammar at the joint
            iu = np.triu_indices(6)
            Uw = sq.pair_counts(lab, cid, 6).astype(float)
            Ew = sq.pair_expect_N2(lab, cid, 6)
            for (i, j) in zip(*iu):
                let_rows.append(dict(type="within", a=LETTERS[i], b=LETTERS[j], O=Uw[i, j], E=Ew[i, j]))
            for typ in TYPES:
                m = Q.type.values == typ
                C = np.zeros((6, 6))
                np.add.at(C, (lab[near_a[m]], lab[near_b[m]]), 1.0)
                U = C + C.T
                U[np.diag_indices(6)] = np.diag(C)
                M = Pi[ca[m]].T @ Pi[cb[m]]
                EU = M + M.T
                EU[np.diag_indices(6)] = np.diag(M)
                for (i, j) in zip(*iu):
                    let_rows.append(dict(type=typ, a=LETTERS[i], b=LETTERS[j], O=U[i, j], E=EU[i, j]))
    B = pd.DataFrame(rows)
    out_dir = os.path.join(a.out, city)
    os.makedirs(out_dir, exist_ok=True)
    B.to_csv(os.path.join(out_dir, "bands.csv"), index=False)
    pd.DataFrame(let_rows).to_csv(os.path.join(out_dir, "letters6.csv"), index=False)
    # connectors and ends
    ends_seg = ends[ends.seg.isin(set(G.seg.dropna().astype(int)))]
    summ = dict(city=city, segments=int(len(seg)), segments_with_sites=int(len(G)), sites=int(len(S)),
                share_segments_named=float(np.mean([v is not None for v in seg.name.values])),
                ends_with_sites=int(len(ends_seg)),
                share_ends_dead=float((ends_seg.deg == 1).mean()), share_ends_pseudo=float((ends_seg.deg == 2).mean()),
                share_ends_junction=float((ends_seg.deg >= 3).mean()),
                pairs_all={t: int((P.type == t).sum()) for t in TYPES},
                pairs_used={t: int((Q.type == t).sum()) for t in TYPES},
                through_same_name_share=float(Q.same_name[Q.type == "through"].mean()) if (Q.type == "through").any() else None,
                turn_same_name_share=float(Q.same_name[Q.type == "turn"].mean()) if (Q.type == "turn").any() else None,
                median_gap={t: float(Q.gap[Q.type == t].median()) if (Q.type == t).any() else None for t in TYPES},
                seconds=round(time.time() - t0, 1))
    A = B[B.band == -1].set_index(["type", "level"])
    summ["ratio"] = {f"{t}|{lv}": float(A.loc[(t, lv), "O"] / A.loc[(t, lv), "E"]) if A.loc[(t, lv), "E"] > 0 else None
                     for t, lv in A.index}
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f)
    r = summ["ratio"]
    fmt = lambda k: f"{r[k]:.2f}" if r.get(k) is not None else "-"  # noqa: E731
    print(f"  {city}: pairs pseudo/through/turn {summ['pairs_used']['pseudo']}/{summ['pairs_used']['through']}/"
          f"{summ['pairs_used']['turn']}; same L2 obs/N2 within {fmt('within|l2')}, pseudo {fmt('pseudo|l2')}, "
          f"through {fmt('through|l2')} (far {fmt('through_far|l2')}), turn {fmt('turn|l2')} "
          f"(far {fmt('turn_far|l2')}) | {summ['seconds']} s", flush=True)


# ----------------------------------------------------------------------------- B. street units
def build_units(city, a, seg, P, S, unit):
    """Site-level chains of joined segments (see module docstring)."""
    t0 = time.time()
    st = pd.read_parquet(os.path.join(a.chains, a.config, city, f"{city}_segments.parquet"))
    st = st[st.street_length_m > 0]
    raw_of = pd.Series(np.arange(len(seg)), index=seg.id.values)
    st["seg"] = st.street_id.map(raw_of)
    st = st.dropna(subset=["seg"])
    st["seg"] = st.seg.astype(int)
    Lmain = pd.Series(st.street_length_m.values, index=st.seg.values)
    inmain = set(st.seg.values)
    # joins: each segment end has at most one partner
    J = P[P.type.isin(UNIT_JOINS[unit]) & P.seg_a.isin(inmain) & P.seg_b.isin(inmain)]
    partner = {}
    for sa_, ea_, sb_, eb_ in zip(J.seg_a.values, J.end_a.values, J.seg_b.values, J.end_b.values):
        if (sa_, ea_) in partner or (sb_, eb_) in partner:
            continue
        partner[(sa_, ea_)] = (sb_, eb_)
        partner[(sb_, eb_)] = (sa_, ea_)
    # walk the paths (or break the cycles) of joined segments
    unit_of, rank_of, rev_of = {}, {}, {}
    units = []
    for s0 in st.seg.values:
        if s0 in unit_of:
            continue
        s, e = s0, 0
        steps = 0
        while (s, e) in partner and steps <= len(partner):
            s2, e2 = partner[(s, e)]
            s, e = s2, 1 - e2
            steps += 1
            if s == s0:
                break
        u = len(units)
        order = []
        cur, enter = s, e                    # enter the first segment at its free end
        while True:
            unit_of[cur], rank_of[cur], rev_of[cur] = u, len(order), enter == 1
            order.append(cur)
            nxt = partner.get((cur, 1 - enter))
            if nxt is None or nxt[0] in unit_of:
                break
            cur, enter = nxt
        units.append(order)
    U = pd.DataFrame({"seg": np.concatenate([np.array(o) for o in units]),
                      "unit": np.repeat(np.arange(len(units)), [len(o) for o in units]),
                      "rank": np.concatenate([np.arange(len(o)) for o in units])})
    U["L"] = U.seg.map(Lmain).values
    U["offset"] = U.groupby("unit").L.cumsum().values - U.L.values
    U["rev"] = U.seg.map(rev_of).values
    ulen = U.groupby("unit").L.sum()
    # sites laid along their unit
    T = S[S.seg.notna()][["seg", "x", "l2", "l1", "n_pois"]].copy()
    T["seg"] = T.seg.astype(int)
    T = T[T.seg.isin(inmain)]
    T = T.merge(U[["seg", "unit", "rank", "offset", "rev"]], on="seg", how="inner")
    T["L"] = T.seg.map(Lmain).values
    T["xu"] = T.offset + np.where(T.rev, T.L - T.x, T.x)
    T = T.sort_values(["unit", "rank", "xu"], kind="mergesort").reset_index(drop=True)
    T["poi_id"] = np.arange(len(T), dtype=np.int64)
    T["street_length_m"] = T.unit.map(ulen).values
    pois = pd.DataFrame({"poi_id": T.poi_id.values, "street_id": T.unit.values.astype(np.int64),
                         "pos": np.clip(T.xu.values / T.street_length_m.values, 0, 1), "dist_m": 0.0,
                         "category": T.l2.values, "l1": T.l1.values, "l2": T.l2.values, "confidence": 1.0,
                         "segment_id": seg.id.values[T.seg.values], "n_pois_site": T.n_pois.values})
    n_site = T.groupby("unit").size()
    nseg = U.groupby("unit").size()
    chains = pd.DataFrame({"street_id": n_site.index.values.astype(np.int64),
                           "street_class": seg.cls.values[U.groupby("unit").seg.first().reindex(n_site.index).values],
                           "street_length_m": ulen.reindex(n_site.index).values,
                           "n_poi": n_site.values, "n_segments": nseg.reindex(n_site.index).values})
    out = os.path.join(a.chains, f"sites_{unit}", city)
    os.makedirs(out, exist_ok=True)
    pois.to_parquet(os.path.join(out, f"{city}_pois.parquet"), index=False)
    chains.to_parquet(os.path.join(out, f"{city}_chains.parquet"), index=False)
    w = T.groupby("unit").size()
    log = dict(city=city, unit=unit, joins=int(len(partner) // 2), segments=int(len(st)),
               units=int(len(units)), units_with_sites=int(len(chains)), sites=int(len(T)),
               sites_main=int(len(S)),
               segments_per_unit_site_weighted=float((nseg.reindex(w.index) * w).sum() / w.sum()),
               share_sites_on_joined=float(w[nseg.reindex(w.index) > 1].sum() / w.sum()),
               length_site_weighted_m=float((ulen.reindex(w.index) * w).sum() / w.sum()),
               segment_length_site_weighted_m=float((S.L * 1.0).mean()),
               note="one record per site of the main analysis (s01 main, R = %g m); run the analyses with --R 0" % a.R,
               seconds=round(time.time() - t0, 1))
    with open(os.path.join(out, f"{city}_build_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    print(f"  {city} [{unit}]: {log['joins']} joins; {log['units_with_sites']} streets with sites "
          f"({int(S.cid.nunique())} segments); sites on joined streets {log['share_sites_on_joined']:.2f}; "
          f"site-weighted length {log['segment_length_site_weighted_m']:.0f} -> {log['length_site_weighted_m']:.0f} m"
          f"; sites {log['sites']}/{len(S)}", flush=True)


# ----------------------------------------------------------------------------- driver
def process_city(city, a):
    seg_path = os.path.join(a.input, city, f"{city}_segment.geoparquet")
    if not os.path.exists(seg_path):
        print(f"  {city}: no raw segment file, skipped", flush=True)
        return
    do_j = a.joints and (a.overwrite or not os.path.exists(os.path.join(a.out, city, "summary.json")))
    todo = [u for u in a.units if a.build and (a.overwrite or not os.path.exists(
        os.path.join(a.chains, f"sites_{u}", city, f"{city}_build_log.json")))]
    if not do_j and not todo:
        return
    seg, ends, u0, u1 = segment_table(seg_path)
    P = end_pairs(seg, ends, u0, u1, a.max_deflect)
    S = city_sites(a, city, seg)
    if do_j:
        joints_city(city, a, seg, ends, P, S)
    for u in todo:
        build_units(city, a, seg, P, S, u)


def aggregate(a):
    cities = sorted(c for c in os.listdir(a.out) if os.path.exists(os.path.join(a.out, c, "summary.json")))
    B = pd.concat([pd.read_csv(os.path.join(a.out, c, "bands.csv")).assign(city=c) for c in cities])
    B["ratio"] = B.O / B.E.replace(0, np.nan)
    g = B.groupby(["type", "band", "level"]).agg(n=("n", "sum"), O=("O", "sum"), E=("E", "sum"),
                                                 E1=("E1", "sum")).reset_index()
    g["pooled_ratio"] = g.O / g.E
    g["E2_over_E1"] = g.E / g.E1
    ok = B[B.n >= 30]
    med = ok.groupby(["type", "band", "level"]).agg(cities=("city", "nunique"), median_city_ratio=("ratio", "median"),
                                                     above=("ratio", lambda r: int((r > 1).sum()))).reset_index()
    g = g.merge(med, on=["type", "band", "level"], how="left")
    g.to_csv(os.path.join(a.out, "_joints_bands.csv"), index=False)
    # near vs far, city by city
    A = B[B.band == -1].pivot_table(index=["city", "level"], columns="type", values="ratio")
    lines = [f"{len(cities)} cities. Same label across a joint, observed / N2 on both segments "
             "(pooled; median city; cities above 1 among those with >= 30 pairs)."]
    S = pd.DataFrame([json.load(open(os.path.join(a.out, c, "summary.json"), encoding="utf-8")) for c in cities])
    lines.append(f"segment ends (segments with sites): junction {S.share_ends_junction.median():.2f}, pseudo-node "
                 f"{S.share_ends_pseudo.median():.2f}, dead end {S.share_ends_dead.median():.2f} (median city); "
                 f"segments named {S.share_segments_named.median():.2f} ({S.share_segments_named.min():.2f}-"
                 f"{S.share_segments_named.max():.2f})")
    for t in TYPES:
        n = S.pairs_used.map(lambda d: d[t])
        gap = S.median_gap.map(lambda d: d[t])
        lines.append(f"pairs used, {t}: median city {n.median():.0f} (total {n.sum()}); median gap {gap.median():.0f} m")
    for lev in LEVELS:
        lines.append(f"[{lev}]")
        for t in ["within"] + TYPES + ["through_samename"] + [x + "_far" for x in TYPES]:
            r = g[(g.type == t) & (g.band == -1) & (g.level == lev)]
            if not len(r):
                continue
            r = r.iloc[0]
            lines.append(f"  {t:17s} pooled {r.pooled_ratio:.3f}  median city {r.median_city_ratio:.3f}  "
                         f"above 1 {r.above:.0f}/{r.cities:.0f}  E2/E1 {r.E2_over_E1:.2f}  pairs {r.n:.0f}")
        for t in TYPES:
            if (lev in A.index.get_level_values(1)) and t in A and f"{t}_far" in A:
                x = A.xs(lev, level="level")[[t, f"{t}_far"]].dropna()
                lines.append(f"  {t}: near > far in {(x[t] > x[f'{t}_far']).sum()}/{len(x)} cities")
        lines.append("  by gap band (pooled ratio; median city):")
        for b, (lo, hi) in enumerate(BANDS):
            parts = []
            for t in ["within"] + TYPES:
                r = g[(g.type == t) & (g.band == b) & (g.level == lev)]
                if len(r):
                    r = r.iloc[0]
                    parts.append(f"{t} {r.pooled_ratio:.2f}; {r.median_city_ratio:.2f} (n {r.n:.0f})")
            lines.append(f"    {lo:g}-{hi:g} m: " + " | ".join(parts))
    Lt = pd.concat([pd.read_csv(os.path.join(a.out, c, "letters6.csv")).assign(city=c) for c in cities])
    Lg = Lt.groupby(["type", "a", "b"])[["O", "E"]].sum().reset_index()
    Lg["ratio"] = Lg.O / Lg.E
    Lg.to_csv(os.path.join(a.out, "_joints_letters6.csv"), index=False)
    W = Lg[Lg.type == "within"].set_index(["a", "b"]).ratio
    lines.append("six-letter pairs (21), log(O/E) pooled: agreement with neighbours inside segments")
    for t in TYPES:
        X = Lg[Lg.type == t].set_index(["a", "b"]).ratio
        j = pd.concat([np.log(W).rename("w"), np.log(X).rename("x")], axis=1).dropna()
        sgn = (np.sign(j.w) == np.sign(j.x)).mean()
        lines.append(f"  {t}: Pearson {j.w.corr(j.x):.2f}, same sign {sgn:.0%}; "
                     + ", ".join(f"{a_}{b_} {X.loc[(a_, b_)]:.2f}" for a_, b_ in [("F", "F"), ("S", "S"),
                                                                              ("B", "B"), ("B", "F"), ("C", "F")]
                                 if (a_, b_) in X.index))
    txt = "\n".join(lines)
    open(os.path.join(a.out, "_report.txt"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)


def compare_units(a):
    """Key measures (as s17) on the joined streets vs the main analysis, city by city."""
    from s17_osm import EXPECT, city_measures, run_paths
    base = a.base
    main_seq = os.path.join(base, "sequence", "main", "R3")
    cities = sorted(c for c in os.listdir(main_seq) if os.path.exists(os.path.join(main_seq, c, "summary.json")))
    frames = [city_measures(cities, run_paths(base), "segment")]
    for u in a.units:
        if u == "seg":
            continue
        paths = {"sequence": os.path.join(base, "sequence", f"sites_{u}", "R0"),
                 "grammar": os.path.join(base, f"grammar_{u}", "R0"),
                 "phrases": os.path.join(base, f"phrases_{u}", "R0"),
                 "local_diversity": os.path.join(base, f"local_diversity_{u}", "R0"),
                 "linkers": os.path.join(base, f"linkers_{u}", "R0")}
        frames.append(city_measures(cities, paths, u))
    M = pd.concat(frames, ignore_index=True)
    os.makedirs(a.out, exist_ok=True)
    M.to_csv(os.path.join(a.out, "_units_comparison.csv"), index=False)
    base_df = frames[0].set_index("city")
    lines = ["Street units: main = one segment; j2j = segments joined across pseudo-nodes (junction to junction); "
             "stroke = also joined straight on through junctions. Same sites; same nulls and measures.",
             "measure: segment median | unit median | cities on the side of the rule (unit) | median city ratio unit/segment"]
    for u_df in frames[1:]:
        u = u_df.source.iloc[0]
        D = u_df.set_index("city")
        lines.append(f"[{u}]")
        logs = [json.load(open(p, encoding="utf-8")) for p in (os.path.join(a.chains, f"sites_{u}", c, f"{c}_build_log.json")
                                             for c in cities) if os.path.exists(p)]
        if logs:
            Lg = pd.DataFrame(logs)
            lines.append(f"  sites on joined streets {Lg.share_sites_on_joined.median():.2f} (median city); "
                         f"segments per street (site-weighted) {Lg.segments_per_unit_site_weighted.median():.2f}; "
                         f"street length (site-weighted) {Lg.segment_length_site_weighted_m.median():.0f} -> "
                         f"{Lg.length_site_weighted_m.median():.0f} m")
        for m, sign in EXPECT.items():
            if m not in D or m not in base_df:
                continue
            j = pd.concat([base_df[m].rename("s"), D[m].rename("u")], axis=1).dropna()
            if not len(j):
                continue
            side = f"{int(((j.u - 1) * sign > 0).sum())}/{len(j)}" if sign else "n/a"
            lines.append(f"  {m}: {j.s.median():.3f} | {j.u.median():.3f} | {side} | {(j.u / j.s).median():.3f}")
    # small facilities between two functions, relative to the other categories on the same streets
    K = units_linkers(base, cities, [u for u in a.units if u != "seg"])
    if len(K):
        K.to_csv(os.path.join(a.out, "_units_linkers.csv"), index=False)
        lines.append("between two functions (obs/N2), relative to the other categories: median city ratio "
                     "(cities above the other categories)")
        for u in K.unit.unique():
            parts = []
            for grp in ("personal services", "small public services", "everyday commerce", "original catalysts"):
                d = K[(K.unit == u) & (K.group == grp)]
                if len(d):
                    parts.append(f"{grp} {d.vs_other.median():.3f} ({int((d.vs_other > 1).sum())}/{len(d)})")
            lines.append(f"  {u}: " + "; ".join(parts))
    txt = "\n".join(lines)
    open(os.path.join(a.out, "_units_report.txt"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)


def units_linkers(base, cities, units):
    """s11 'between two functions' (obs/N2) per city, unit and predefined group, and relative to the
    other categories on the same streets; unit 'segment' is the main run."""
    from s11_linkers import GROUPS as LG
    gmap = {lab: grp for grp, ls in LG.items() for lab in ls}
    rows = []
    for u, rd in [("segment", os.path.join(base, "linkers", "R3"))] + \
                 [(u, os.path.join(base, f"linkers_{u}", "R0")) for u in units]:
        for c in cities:
            p = os.path.join(rd, c, "linkers.csv")
            if not os.path.exists(p):
                continue
            K = pd.read_csv(p)
            K["group"] = K.label.map(gmap).fillna("other")
            g = K.groupby("group")[["joins", "joins_N2"]].sum()
            other = g.loc["other", "joins"] / g.loc["other", "joins_N2"]
            for grp in g.index:
                r = g.loc[grp, "joins"] / g.loc[grp, "joins_N2"]
                rows.append(dict(unit=u, city=c, group=grp, joins=g.loc[grp, "joins"],
                                 joins_N2=g.loc[grp, "joins_N2"], ratio=r, vs_other=r / other))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cities", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--joints", action="store_true", help="A: same label across segment ends")
    ap.add_argument("--build", action="store_true", help="B: site-level chains of joined streets")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--compare", action="store_true", help="key measures, main vs joined streets")
    ap.add_argument("--units", nargs="+", default=["j2j", "stroke"], choices=list(UNIT_JOINS))
    ap.add_argument("--input", default="data/input/city_v2")
    ap.add_argument("--chains", default="data/output/revision/chains")
    ap.add_argument("--config", default="main")
    ap.add_argument("--base", default="data/output/revision")
    ap.add_argument("--out", default="data/output/revision/joints")
    ap.add_argument("--R", type=float, default=3.0)
    ap.add_argument("--max-deflect", dest="max_deflect", type=float, default=30.0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--time-limit", dest="time_limit", type=float, default=None)
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a)
        return
    if a.compare:
        compare_units(a)
        return
    root = os.path.join(a.chains, a.config)
    cities = sorted(c for c in os.listdir(root) if c in REGION) if a.all else a.cities
    t0 = time.time()
    for c in cities:
        if a.time_limit and time.time() - t0 > a.time_limit:
            print("time limit reached; re-run to continue", flush=True)
            break
        try:
            process_city(c, a)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"FAILED {c}: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
