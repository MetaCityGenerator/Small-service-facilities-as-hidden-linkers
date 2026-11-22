"""
Step s16 - the sequential network, raw and corrected.

The original manuscript built networks of POI types from the functional chains and read
'catalysts' off their centrality (betweenness, CTP). This step rebuilds that network from the
street sequences (sites as s04, level-2 categories) and asks what its edges and centralities
measure, then corrects it with the null models used throughout the revision.

Raw network (as the original): nodes = categories with >= --min-sites sites in the city; edge
weight O_ab = neighbouring site pairs with labels a and b (a != b); distance 1/O_ab for
weighted betweenness. Every raw edge weight factorises exactly:
    O_ab  =  E1_ab   x   (E2_ab / E1_ab)   x   (O_ab / E2_ab)
             frequency   aggregation           order
(E1: expected pairs with the labels shuffled across the city, N1; E2: shuffled within each
street, N2). Per city: the share of the variance of ln O_ab (pairs with E2 >= --min-E) that
frequency, then aggregation, explain; the centralities of the raw network against category
frequency; and the same centralities in raw networks of randomly arranged copies of the city
(--reps shuffles each of N1 and N2). If a random city gives the same 'catalysts', raw
centrality does not measure arrangement.

Corrected network (order layer): w_ab = ln((O_ab + 0.5) / (E2_ab + 0.5)) for pairs with
E2_ab >= --min-E; > 0 attraction, < 0 avoidance. Its positive part is the network of who sits
next to whom beyond each street's composition. Families of categories, three ways:
  domain   level-1 domains (the taxonomy)
  street   modules of the consensus street-layer network ln(E2/E1) (who shares streets)
  order    modules of the consensus order-layer network ln(O/E2) itself
(consensus = median across cities, s13; modules by Louvain on positive weights, best of
--seeds runs). Linkers: participation coefficient P_a = 1 - sum_m (s_am / s_a)^2 of a's
positive cross-category weight over the families (Guimera & Amaral 2005), against a null that
reallocates a's positive weights at random among its measurable partners (--perm draws):
linker score L_a = P_a - E[P_a | null] (> 0: attraction spread across families more evenly
than chance; < 0: concentrated in some families). Also the betweenness of the corrected
positive network (distance 1/w). Within-city percentiles; groups as s11; validation against
the sequence measure of s11 (site between two different functions, observed / N2).

Reliability: are a category's ranks a property of the category? The cities are split at random
into two halves (--splits times); each category's median within-city percentile in each half
(categories in >= --min-cities cities, and in >= --min-half cities of each half); Spearman
between the halves, median and 5-95% over the splits, with the Spearman-Brown value for all
cities.

Per city: <out>/R<R>/<city>/nodes.csv, summary.json
Aggregate: _modules.csv, _consensus_edges.csv, _nodes_all.csv, _labels.csv, _groups.csv,
           _cities.csv, _reliability.csv, _report.txt

Usage  python code/s16_networks.py --all [--time-limit 170]
       python code/s16_networks.py --aggregate
       python code/s16_networks.py --reliability     (only the reliability, from _nodes_all.csv)
Needs networkx (pip install networkx).
"""
import argparse
import json
import os
import sys
import time
import zlib

import networkx as nx
import numpy as np
import pandas as pd
from networkx.algorithms.community import louvain_communities, modularity

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seqlib as sq  # noqa: E402
from s11_linkers import GROUPS as LINK_GROUPS  # noqa: E402
from s13_pair_rules import pair_expect_N1, sign_p  # noqa: E402
from regions import REGION  # noqa: E402

ORIGINAL_CATALYSTS = ["professional_service", "personal_or_beauty_service", "shopping", "restaurant",
                      "fashion_and_apparel_store", "real_estate_service", "financial_service"]
DOMAINS = {"food_and_drink", "shopping", "services_and_business", "lifestyle_services", "health_care",
           "education", "community_and_government", "cultural_and_historic", "arts_and_entertainment",
           "sports_and_recreation", "lodging", "travel_and_transportation", "geographic_entities"}


# ----------------------------------------------------------------------------- statistics
def spearman(x, y):
    """Spearman correlation over the pairs where both values are finite."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5:
        return np.nan
    rx, ry = pd.Series(x[m]).rank().values, pd.Series(y[m]).rank().values
    if np.std(rx) == 0 or np.std(ry) == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def top_overlap(x, y, k=10):
    """Shared members of the top k of two scores (same index order)."""
    ix, iy = set(np.argsort(-np.asarray(x))[:k]), set(np.argsort(-np.asarray(y))[:k])
    return len(ix & iy)


def raw_centralities(W, names):
    """Strength, degree, weighted and binary betweenness, eigenvector centrality of a weighted
    undirected network given by the symmetric matrix W (zero diagonal)."""
    n = len(names)
    iu = np.triu_indices(n, 1)
    m = W[iu] > 0
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from((int(i), int(j), {"w": float(w), "dist": 1.0 / float(w)})
                     for i, j, w in zip(iu[0][m], iu[1][m], W[iu][m]))
    bw = nx.betweenness_centrality(G, weight="dist", normalized=True)
    bb = nx.betweenness_centrality(G, weight=None, normalized=True)
    vals, vecs = np.linalg.eigh(W)
    ev = np.abs(vecs[:, -1])
    return pd.DataFrame({"label": names, "strength": W.sum(1), "degree": (W > 0).sum(1),
                         "betweenness": [bw[i] for i in range(n)], "betweenness_binary": [bb[i] for i in range(n)],
                         "eigenvector": ev / ev.max() if ev.max() > 0 else ev})


def variance_shares(O, E1, E2, min_E):
    """Share of the variance of ln O over pairs (E2 >= min_E, O > 0) explained by frequency
    (ln E1) and by frequency + aggregation (ln E2); the rest is order (ln O/E2)."""
    m = (E2 >= min_E) & (O > 0) & (E1 > 0)
    if m.sum() < 10:
        return {}
    y, f, g = np.log(O[m]), np.log(E1[m]), np.log(E2[m])
    tot = y.var()
    r_f = 1 - np.var(y - f) / tot          # ln O = ln E1 + residual
    r_fg = 1 - np.var(y - g) / tot         # ln O = ln E2 + residual (ln E2 = ln E1 + aggregation)
    return {"pairs": int(m.sum()), "var_lnO": float(tot), "share_frequency": float(r_f),
            "share_frequency_aggregation": float(r_fg), "share_order": float(1 - r_fg),
            "sd_ln_E1": float(f.std()), "sd_ln_aggregation": float((g - f).std()), "sd_ln_order": float((y - g).std())}


# ----------------------------------------------------------------------------- city
def analyse_city(city, a):
    out_dir = os.path.join(a.out, f"R{a.R:g}", city)
    if os.path.exists(os.path.join(out_dir, "summary.json")) and not a.overwrite:
        return
    t0 = time.time()
    rng = np.random.default_rng([a.seed, zlib.crc32(city.encode())])
    po = sq.load_pois(os.path.join(a.chains, a.config), city)
    _, S = sq.make_sites(po, a.R)
    cid = S.cid.values.astype(np.int64)
    lab, cats = sq.codes(S.l2.values)
    K = len(cats)
    n_a = np.bincount(lab, minlength=K)
    l1_of = S.groupby("l2").l1.first().reindex(cats).values
    keep = np.flatnonzero(n_a >= a.min_sites)
    names = cats[keep]

    def sub(M):
        X = M[np.ix_(keep, keep)].astype(float)
        np.fill_diagonal(X, 0)
        return X
    O = sq.pair_counts(lab, cid, K).astype(float)
    E2 = sq.pair_expect_N2(lab, cid, K)
    E1 = pair_expect_N1(lab, cid, K)
    Ok, E1k, E2k = sub(O), sub(E1), sub(E2)
    iu = np.triu_indices(len(keep), 1)
    summ = {"city": city, "sites": int(len(S)), "labels": int(K), "nodes": int(len(keep)),
            **variance_shares(Ok[iu], E1k[iu], E2k[iu], a.min_E)}
    obs = raw_centralities(Ok, names)
    sims, reps = {}, {}
    for null, fn in (("N1", lambda: sq.shuffle_city(lab, rng)), ("N2", lambda: sq.shuffle_street(lab, cid, rng))):
        frames = [raw_centralities(sub(sq.pair_counts(fn(), cid, K)), names) for _ in range(a.reps)]
        sims[null] = pd.concat(frames).groupby("label", sort=False).mean().reindex(names)
        reps[null] = frames
    nodes = obs.copy()
    nodes.insert(0, "city", city)
    nodes.insert(2, "l1", l1_of[keep])
    nodes.insert(3, "sites", n_a[keep])
    for null in ("N1", "N2"):
        for col in ("strength", "betweenness", "betweenness_binary", "eigenvector"):
            nodes[f"{col}_{null}"] = sims[null][col].values
    for col in ("strength", "betweenness", "betweenness_binary", "eigenvector"):
        summ[f"rho_{col}_sites"] = spearman(nodes[col], nodes.sites)
        for null in ("N1", "N2"):
            summ[f"rho_{col}_{null}"] = spearman(nodes[col], nodes[f"{col}_{null}"])
            summ[f"top10_{col}_{null}"] = top_overlap(nodes[col], nodes[f"{col}_{null}"])
            if a.reps >= 2:   # two random copies of the city against each other: the noise ceiling
                r0, r1 = reps[null][0][col].values, reps[null][1][col].values
                summ[f"rho_{col}_{null}_vs_{null}"] = spearman(r0, r1)
                summ[f"top10_{col}_{null}_vs_{null}"] = top_overlap(r0, r1)
    summ["seconds"] = round(time.time() - t0, 1)
    os.makedirs(out_dir, exist_ok=True)
    nodes.to_csv(os.path.join(out_dir, "nodes.csv"), index=False)
    json.dump(summ, open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8"), indent=1)
    print(f"{city}: {len(keep)} nodes | ln O variance: frequency {summ.get('share_frequency', np.nan):.0%}, "
          f"+ aggregation {summ.get('share_frequency_aggregation', np.nan):.0%} | betweenness vs sites rho "
          f"{summ['rho_betweenness_sites']:.2f}, vs N2 city {summ['rho_betweenness_N2']:.2f} "
          f"(top 10 shared {summ['top10_betweenness_N2']}) | {summ['seconds']} s", flush=True)


# ----------------------------------------------------------------------------- aggregate
def best_partition(G, seeds, resolution=1.0):
    if G.number_of_edges() == 0:        # no consensus edges (too few cities): every category on its own
        return [{n} for n in G.nodes], float("nan")
    best, best_q = None, -1
    for s in range(seeds):
        part = louvain_communities(G, weight="w", resolution=resolution, seed=s)
        q = modularity(G, part, weight="w")
        if q > best_q:
            best, best_q = part, q
    return best, best_q


def consensus_modules(C, col, labels, seeds):
    """Louvain modules of the consensus positive network: weight ln(median ratio) where > 0."""
    d = C[(C.a != C.b) & C.a.isin(labels) & C.b.isin(labels)]
    w = np.log(d[col].clip(lower=1e-9))
    G = nx.Graph()
    G.add_nodes_from(labels)
    G.add_edges_from((r.a, r.b, {"w": float(x)}) for r, x in zip(d.itertuples(), w) if x > 0)
    part, q = best_partition(G, seeds)
    mod, k = {}, 0
    for members in sorted(part, key=len, reverse=True):
        if len(members) < 2:            # isolated categories form no family
            continue
        for lbl in members:
            mod[lbl] = k
        k += 1
    return mod, q, G


def participation(wrow, fam_of_partner, n_fam):
    s = np.bincount(fam_of_partner, weights=wrow, minlength=n_fam)
    tot = s.sum()
    return np.nan if tot <= 0 else 1.0 - float(((s / tot) ** 2).sum())


def city_corrected(city, a, nodes_c, fams, rng):
    """Participation, linker score and corrected betweenness for the nodes of one city."""
    p = os.path.join(a.grammar, f"R{a.R:g}", city, "pairs_l2.csv")
    if not os.path.exists(p):
        return None
    P = pd.read_csv(p)
    names = list(nodes_c.label)
    idx = {n: i for i, n in enumerate(names)}
    P = P[(P.a != P.b) & P.a.isin(idx) & P.b.isin(idx) & (P.E2 >= a.min_E)]
    n = len(names)
    W = np.full((n, n), np.nan)
    i, j = P.a.map(idx).values, P.b.map(idx).values
    w = np.log((P.O.values + 0.5) / (P.E2.values + 0.5))
    W[i, j] = w
    W[j, i] = w
    out = pd.DataFrame({"label": names})
    measurable = np.isfinite(W)
    out["partners"] = measurable.sum(1)
    Wp = np.where(measurable, np.clip(W, 0, None), 0.0)
    Wn = np.where(measurable, np.clip(-W, 0, None), 0.0)
    out["pos_strength"] = Wp.sum(1)
    out["neg_strength"] = Wn.sum(1)
    out["mean_w"] = np.where(out.partners > 0, np.nansum(np.where(measurable, W, 0), 1) / out.partners.clip(lower=1),
                             np.nan)
    for fam_name, fam in fams.items():
        codes = pd.Series([fam.get(nm, -1) for nm in names])
        known = codes.values >= 0
        fcodes = np.where(known, codes.values, 0)
        nf = int(fcodes.max()) + 1
        Pobs, Pnull = np.full(n, np.nan), np.full(n, np.nan)
        for k in range(n):
            part = np.flatnonzero(measurable[k] & known)
            if len(part) < a.min_partners or not known[k]:
                continue
            wk = Wp[k, part]
            if wk.sum() <= 0:
                continue
            Pobs[k] = participation(wk, fcodes[part], nf)
            sims = [participation(rng.permutation(wk), fcodes[part], nf) for _ in range(a.perm)]
            Pnull[k] = float(np.mean(sims))
        out[f"P_{fam_name}"] = Pobs
        out[f"Pnull_{fam_name}"] = Pnull
        out[f"L_{fam_name}"] = Pobs - Pnull
    # betweenness of the corrected positive network
    G = nx.Graph()
    G.add_nodes_from(range(n))
    iu = np.triu_indices(n, 1)
    m = Wp[iu] > 0
    G.add_edges_from((int(x), int(y), {"dist": 1.0 / float(v)}) for x, y, v in zip(iu[0][m], iu[1][m], Wp[iu][m]))
    bw = nx.betweenness_centrality(G, weight="dist", normalized=True)
    out["betweenness_corrected"] = [bw[k] for k in range(n)]
    return out


def group_of_label(lbl):
    for g, ls in LINK_GROUPS.items():
        if lbl in ls:
            return g
    return "other labels"


REL_COLS = ["sites", "betweenness_binary", "betweenness", "eigenvector", "betweenness_corrected", "P_domain",
            "L_domain", "L_street", "L_order", "mean_w"]


def split_half(A, labels, min_half, splits, seed):
    """Split-half reliability of the category ranks (median within-city percentile) across cities."""
    rng = np.random.default_rng(seed)
    cities = np.array(sorted(A.city.unique()))
    d0 = A[A.label.isin(labels)]
    rows = []
    rho = {c: [] for c in REL_COLS}
    ncat = {c: [] for c in REL_COLS}
    for _ in range(splits):
        half = d0.city.isin(set(rng.permutation(cities)[: len(cities) // 2]))
        for c in REL_COLS:
            ga = d0[half].groupby("label")[f"{c}_pct"].agg(["median", "count"])
            gb = d0[~half].groupby("label")[f"{c}_pct"].agg(["median", "count"])
            j = ga.join(gb, lsuffix="_a", rsuffix="_b", how="inner")
            j = j[(j.count_a >= min_half) & (j.count_b >= min_half)]
            rho[c].append(spearman(j.median_a, j.median_b))
            ncat[c].append(len(j))
    for c in REL_COLS:
        v = np.array(rho[c], float)
        v = v[np.isfinite(v)]
        if not len(v):
            continue
        m = float(np.median(v))
        rows.append({"measure": c, "rho_half": m, "rho_half_p05": float(np.percentile(v, 5)),
                     "rho_half_p95": float(np.percentile(v, 95)), "rho_all_cities": 2 * m / (1 + m),
                     "categories": int(np.median(ncat[c])), "splits": len(v), "min_cities_per_half": min_half})
    return pd.DataFrame(rows)


def reliability_lines(R, cities, min_cities):
    if not len(R):
        return [f"\n7. Reliability of category ranks: not computed ({cities} cities are too few to split into halves)."]
    lines = [f"\n7. Reliability of category ranks: {cities} cities split at random into halves ({R.splits.iloc[0]} "
             f"splits); categories in >= {min_cities} cities and >= {R.min_cities_per_half.iloc[0]} of each half; "
             "Spearman between the halves, median (5-95%), and Spearman-Brown for all cities:"]
    for _, r in R.iterrows():
        lines.append(f"   {r.measure}: {r.rho_half:.2f} ({r.rho_half_p05:.2f}-{r.rho_half_p95:.2f}), all cities "
                     f"{r.rho_all_cities:.2f}; {r.categories} categories")
    return lines


def reliability_only(a):
    root = os.path.join(a.out, f"R{a.R:g}")
    A = pd.read_csv(os.path.join(root, "_nodes_all.csv"))
    labels = set(pd.read_csv(os.path.join(root, "_labels.csv")).label)
    R = split_half(A, labels, a.min_half, a.splits, a.seed)
    R.to_csv(os.path.join(root, "_reliability.csv"), index=False)
    rp = os.path.join(root, "_report.txt")
    rep = open(rp, encoding="utf-8").read().split("\n\n7. Reliability")[0] if os.path.exists(rp) else ""
    rep = rep + "\n" + "\n".join(reliability_lines(R, A.city.nunique(), a.min_cities))
    open(rp, "w", encoding="utf-8").write(rep)
    print("\n".join(reliability_lines(R, A.city.nunique(), a.min_cities)))


def aggregate(a):
    root = os.path.join(a.out, f"R{a.R:g}")
    cities = sorted(c for c in os.listdir(root) if os.path.exists(os.path.join(root, c, "summary.json")))
    rng = np.random.default_rng(a.seed)
    S = pd.DataFrame([json.load(open(os.path.join(root, c, "summary.json"), encoding="utf-8")) for c in cities])
    N = pd.concat([pd.read_csv(os.path.join(root, c, "nodes.csv")) for c in cities], ignore_index=True)
    # consensus families
    C = pd.read_csv(os.path.join(a.grammar, f"R{a.R:g}", "_grammar_l2_pairs.csv"))
    present = N.groupby("label").city.nunique()
    labels = sorted(present[present >= a.min_cities].index)
    l1_of = N.groupby("label").l1.agg(lambda v: v.value_counts().index[0])
    dom_codes = {d: k for k, d in enumerate(sorted(set(l1_of.values)))}
    fams = {"domain": {lbl: dom_codes[l1_of[lbl]] for lbl in l1_of.index}}
    qs = {}
    for name, col in (("street", "med_str"), ("order", "med_ord")):
        mod, q, G = consensus_modules(C, col, labels, a.seeds)
        fams[name] = mod
        qs[name] = q
    M = pd.DataFrame({"label": labels, "l1": [l1_of[x] for x in labels],
                      "street_module": [fams["street"].get(x, -1) for x in labels],
                      "order_module": [fams["order"].get(x, -1) for x in labels],
                      "group": [group_of_label(x) for x in labels]})
    M.to_csv(os.path.join(root, "_modules.csv"), index=False)
    ce = C[(C.a != C.b) & C.a.isin(labels) & C.b.isin(labels)][["a", "b", "cities", "med_ord", "med_str",
                                                                "order_rule", "street_rule"]]
    ce.to_csv(os.path.join(root, "_consensus_edges.csv"), index=False)
    # corrected network per city
    rows = []
    for c in cities:
        nc = N[N.city == c]
        out = city_corrected(c, a, nc, fams, rng)
        if out is None:
            continue
        rows.append(nc.merge(out, on="label", how="left"))
        print(f"  {c}: corrected network done", flush=True)
    A = pd.concat(rows, ignore_index=True)
    A["group"] = A.label.map(group_of_label)
    A["generic"] = A.label.isin(DOMAINS)
    A["original_catalyst"] = A.label.isin(ORIGINAL_CATALYSTS)
    # within-city percentiles (0 = lowest, 1 = highest)
    pct_cols = ["sites", "strength", "betweenness", "betweenness_binary", "eigenvector", "betweenness_corrected",
                "L_domain", "L_street", "L_order", "P_domain", "P_street", "P_order", "mean_w"]
    for col in pct_cols:
        A[f"{col}_pct"] = A.groupby("city")[col].rank(pct=True)
    # frequency dependence of every centrality, per city
    cs = []
    for c, d in A.groupby("city"):
        r = {"city": c}
        for col in ["strength", "betweenness", "betweenness_binary", "eigenvector", "betweenness_corrected",
                    "L_domain", "L_street", "L_order", "P_order", "mean_w"]:
            r[f"rho_{col}_sites"] = spearman(d[col], d.sites) if d[col].notna().sum() > 5 else np.nan
        r["rho_raw_vs_corrected_betweenness"] = spearman(d.betweenness, d.betweenness_corrected)
        cs.append(r)
    CS = S.merge(pd.DataFrame(cs), on="city", how="left", suffixes=("", "_agg"))
    CS.to_csv(os.path.join(root, "_cities.csv"), index=False)
    A.to_csv(os.path.join(root, "_nodes_all.csv"), index=False)
    # per label across cities
    lk = os.path.join(a.linkers, f"R{a.R:g}", "_linkers_labels.csv")
    joins = None
    if os.path.exists(lk):
        J = pd.read_csv(lk)
        joins = J[(J.measure == "joins") & (J.null == "N2")].set_index("label").pooled_ratio
    agg = {"cities": ("city", "nunique"), "sites": ("sites", "median")}
    for col in pct_cols:
        agg[f"{col}_pct"] = (f"{col}_pct", "median")
    for col in ("L_domain", "L_street", "L_order", "P_order", "betweenness_corrected", "mean_w"):
        agg[col] = (col, "median")
    T = A.groupby("label").agg(**agg).reset_index()
    T = T[T.cities >= a.min_cities].copy()
    for col in ("L_domain", "L_street", "L_order"):
        hi = A.groupby("label")[f"{col}_pct"].apply(lambda v: int((v > 0.5).sum()))
        lo = A.groupby("label")[f"{col}_pct"].apply(lambda v: int((v < 0.5).sum()))
        T[f"{col}_above"] = T.label.map(hi)
        T[f"{col}_below"] = T.label.map(lo)
        T[f"{col}_p"] = [sign_p(int(h), int(h + b)) for h, b in zip(T[f"{col}_above"], T[f"{col}_below"])]
    T["group"] = T.label.map(group_of_label)
    T["generic"] = T.label.isin(DOMAINS)
    T["original_catalyst"] = T.label.isin(ORIGINAL_CATALYSTS)
    if joins is not None:
        T["joins_N2"] = T.label.map(joins)
    T.to_csv(os.path.join(root, "_labels.csv"), index=False)
    REL = split_half(A, set(T.label), a.min_half, a.splits, a.seed)
    REL.to_csv(os.path.join(root, "_reliability.csv"), index=False)
    # groups: per city median percentile, then across cities, paired against 'other labels'
    gr = []
    G1 = A.groupby(["city", "group"])[[f"{c}_pct" for c in pct_cols]].median().reset_index()
    for g in list(LINK_GROUPS) + ["other labels"]:
        d = G1[G1.group == g].set_index("city")
        o = G1[G1.group == "other labels"].set_index("city")
        r = {"group": g, "cities": len(d)}
        for col in pct_cols:
            r[f"{col}_pct"] = d[f"{col}_pct"].median()
            if g != "other labels":
                diff = (d[f"{col}_pct"] - o[f"{col}_pct"].reindex(d.index)).dropna()
                up, dn = int((diff > 0).sum()), int((diff < 0).sum())
                r[f"{col}_vs_other"] = f"{up}:{dn}"
                r[f"{col}_p"] = sign_p(up, up + dn)
        gr.append(r)
    GR = pd.DataFrame(gr)
    GR.to_csv(os.path.join(root, "_groups.csv"), index=False)
    # report
    q = lambda s: f"{s.median():.2f} ({s.quantile(.1):.2f}-{s.quantile(.9):.2f})"  # noqa: E731
    lines = [f"{len(cities)} cities; nodes = level-2 categories with >= {a.min_sites} sites; raw edge = neighbouring "
             f"site pairs; corrected edge = ln(O/E2), pairs with E2 >= {a.min_E}; medians across cities (10-90%)",
             "\n1. What a raw edge weight measures (ln O over category pairs with E2 >= min-E):",
             f"   frequency alone (ln E1) explains {q(S.share_frequency)} of its variance; frequency + aggregation "
             f"(ln E2) {q(S.share_frequency_aggregation)}; order (ln O/E2) is the rest, {q(S.share_order)}",
             f"   spread (sd of ln): frequency {q(S.sd_ln_E1)}, aggregation {q(S.sd_ln_aggregation)}, order "
             f"{q(S.sd_ln_order)}",
             "\n2. Raw-network centrality = frequency? Spearman across categories, per city:"]
    for col in ("strength", "betweenness", "betweenness_binary", "eigenvector"):
        lines.append(f"   {col}: with sites {q(S[f'rho_{col}_sites'])}; with the same network of a city shuffled "
                     f"city-wide (N1) {q(S[f'rho_{col}_N1'])}, top-10 shared {S[f'top10_{col}_N1'].median():.0f}; "
                     f"shuffled within streets (N2) {q(S[f'rho_{col}_N2'])}, top-10 shared "
                     f"{S[f'top10_{col}_N2'].median():.0f}")
        if f"rho_{col}_N2_vs_N2" in S:
            lines.append(f"      noise ceiling, two N2 copies against each other: {q(S[f'rho_{col}_N2_vs_N2'])}, "
                         f"top-10 shared {S[f'top10_{col}_N2_vs_N2'].median():.0f}; two N1 copies "
                         f"{q(S[f'rho_{col}_N1_vs_N1'])}")
    lines.append("\n3. Corrected network (order layer):")
    lines.append(f"   consensus modules: street layer {len(set(fams['street'].values()))} (Q {qs['street']:.2f}), "
                 f"order layer {len(set(fams['order'].values()))} (Q {qs['order']:.2f}); {len(labels)} categories in "
                 f">= {a.min_cities} cities")
    for name in ("street", "order"):
        for k in sorted(set(fams[name].values())):
            mem = [x for x in labels if fams[name].get(x) == k]
            lines.append(f"     {name} module {k} ({len(mem)}): " + ", ".join(mem))
    for col in ("betweenness_corrected", "L_domain", "L_street", "L_order", "mean_w"):
        v = CS[f"rho_{col}_sites"].dropna()
        lines.append(f"   {col}: Spearman with sites {q(v) if len(v) else 'n/a'}")
    lines.append(f"   raw vs corrected betweenness: Spearman {q(CS.rho_raw_vs_corrected_betweenness.dropna())}")
    lines.append("\n4. Groups (median within-city percentile; cities above : below 'other labels', sign-test p):")
    for _, r in GR.iterrows():
        cells = []
        for col in ("sites", "betweenness_binary", "betweenness", "eigenvector", "betweenness_corrected", "L_domain",
                    "L_street", "L_order", "mean_w"):
            s = f"{col} {r[f'{col}_pct']:.2f}"
            if r.group != "other labels":
                s += f" [{r[f'{col}_vs_other']}, p {r[f'{col}_p']:.2g}]"
            cells.append(s)
        lines.append(f"   {r.group} ({r.cities}): " + "; ".join(cells))
    lines.append("\n5. Categories (median within-city percentile across cities):")
    for col, title in (("betweenness_binary_pct", "raw betweenness (binary)"), ("betweenness_pct",
                                                                               "raw betweenness (weighted)"),
                       ("L_domain_pct", "linker score (domain families)"), ("L_street_pct", "linker score (street families)"),
                       ("L_order_pct", "linker score (order families)"), ("betweenness_corrected_pct",
                                                                           "corrected betweenness")):
        s = T.sort_values(col, ascending=False)
        lines.append(f"   top 12 by {title}: " + ", ".join(f"{x} {v:.2f}" for x, v in zip(s.label.head(12), s[col].head(12))))
        lines.append(f"   bottom 8 by {title}: " + ", ".join(f"{x} {v:.2f}" for x, v in zip(s.label.tail(8), s[col].tail(8))))
    oc = T[T.original_catalyst]
    lines.append("   original catalysts (raw binary betweenness pct -> linker score pct, domain / street / order families): "
                 + "; ".join(f"{r.label} {r.betweenness_binary_pct:.2f} -> {r.L_domain_pct:.2f} / {r.L_street_pct:.2f}"
                             f" / {r.L_order_pct:.2f}" for _, r in oc.iterrows()))
    if joins is not None:
        d = T.dropna(subset=["joins_N2"])
        lines.append("\n6. Validation against the street sequence (s11: site between two different functions, obs/N2), "
                     f"Spearman across {len(d)} categories:")
        for col in ("L_domain", "L_street", "L_order", "mean_w", "betweenness_corrected", "betweenness",
                    "betweenness_binary", "sites"):
            x = d[col] if col in d else d[f"{col}_pct"]
            lines.append(f"   {col}: {spearman(x, d.joins_N2):+.2f}")
    lines += reliability_lines(REL, len(cities), a.min_cities)
    rep = "\n".join(lines)
    open(os.path.join(root, "_report.txt"), "w", encoding="utf-8").write(rep)
    print(rep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cities", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--reliability", action="store_true", help="only the split-half reliability (needs _nodes_all.csv)")
    ap.add_argument("--chains", default="data/output/revision/chains")
    ap.add_argument("--config", default="main")
    ap.add_argument("--out", default="data/output/revision/networks")
    ap.add_argument("--grammar", default="data/output/revision/grammar", help="s13 output (pairs, consensus)")
    ap.add_argument("--linkers", default="data/output/revision/linkers", help="s11 output (validation)")
    ap.add_argument("--R", type=float, default=3.0)
    ap.add_argument("--min-sites", dest="min_sites", type=int, default=10)
    ap.add_argument("--min-E", dest="min_E", type=float, default=5.0)
    ap.add_argument("--min-partners", dest="min_partners", type=int, default=5)
    ap.add_argument("--min-cities", dest="min_cities", type=int, default=15)
    ap.add_argument("--reps", type=int, default=3, help="shuffled copies of each city per null (raw networks)")
    ap.add_argument("--perm", type=int, default=200, help="null draws for the participation coefficient")
    ap.add_argument("--seeds", type=int, default=50, help="Louvain runs for the consensus modules")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--splits", type=int, default=200, help="random halves of the cities (reliability)")
    ap.add_argument("--min-half", dest="min_half", type=int, default=5, help="cities per half for a category (reliability)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--time-limit", dest="time_limit", type=float, default=None)
    a = ap.parse_args()
    if a.reliability:
        reliability_only(a)
        return
    if a.aggregate:
        aggregate(a)
        return
    root = os.path.join(a.chains, a.config)
    cities = a.cities or (sorted(c for c in os.listdir(root) if c in REGION) if a.all else [])
    if not cities:
        sys.exit("Give city names, --all or --aggregate")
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
