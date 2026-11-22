"""
Step s04 - order of functions along streets, at the level of sites.

POIs within R metres (default 3 m) of the first POI of a site are merged into one site
(same building or address point), labelled with its most common level-2 category. See
seqlib.py for the null models N1 (city shuffle), N2 (within-street shuffle), N3 (keeps
every adjacent pair) and NC (keeps every same-label pair in place).

Per city it writes to <out>/<config>/R<R>[_variant]/<city>/:
  summary.json   scalars:
                 - same-label adjacency of neighbouring sites: observed, N1, N2, z vs N2
                 - information budget: mutual information of neighbouring sites' labels
                   (level 2 and level 1), observed and under N1, N2, NC, N3; also two
                   steps apart (sites i and i+2)
                 - runs of >= 3 equal labels and recurring 3-6 label sequences under each
                   null model
                 - mixed streets (>= 4 sites, >= 3 labels, no domain above 60 %): order
                   inside them
                 - POI-level same-label adjacency by distance band between neighbours
  pairs_l2.csv   every pair of level-2 labels: neighbouring sites observed vs N2
                 (exact expectation, sd from 30 shuffles)
  pairs_l1.csv   the same for level-1 domains
  roles.csv      interior sites by the domains around them (inside / edge / insert /
                 connector), observed vs N2, per level-2 label
  flanks.csv     non-commercial labels directly next to a commercial block (>= 3
                 consecutive shopping / food sites) vs elsewhere on the same street
  block_ends.csv commercial labels at the two ends of a block (>= 4 sites) vs inside it

Usage (from the repository root)
  python code/s04_sequence.py --all                      # main spec, R = 3 m
  python code/s04_sequence.py --all --R 1                # site radius 1 m
  python code/s04_sequence.py london tokyo --R 0         # POI level
  python code/s04_sequence.py --all --drop generic_leaf  # without generic labels
  python code/s04_sequence.py --aggregate                # cross-city tables
Cities already done are skipped, so an interrupted run can simply be restarted.
"""
import argparse
import json
import os
import sys
import time
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seqlib as sq  # noqa: E402
from regions import REGION  # noqa: E402

GAP_BANDS = [(0, 0.5), (0.5, 3), (3, 10), (10, 30), (30, np.inf)]
ROLE_TYPES = ["inside", "edge", "insert", "connector"]


def run_dir(a):
    tag = f"R{a.R:g}" + (f"_{a.drop}" if a.drop else "") + (f"_conf{a.min_conf:g}" if a.min_conf else "")
    return os.path.join(a.out, a.config, tag)


# ----------------------------------------------------------------------------- pieces
def gap_bands(po):
    """POI level: same-label share of neighbours by distance between them, observed vs N2
    with positions fixed (exact per-street expectation)."""
    cid = po.cid.values
    lab, _ = sq.codes(po.l2.values)
    st = cid[1:] == cid[:-1]
    gap = np.where(st, np.diff(po.x.values), np.inf)
    same = lab[1:] == lab[:-1]
    k = pd.DataFrame({"s": cid, "c": lab}).groupby(["s", "c"]).size()
    n = k.groupby(level=0).sum()
    p = ((k * (k - 1)).groupby(level=0).sum() / (n * (n - 1)).replace(0, np.nan))
    pe = p.reindex(cid[1:]).values
    out = {"poi_pairs": int(st.sum())}
    for lo, hi in GAP_BANDS:
        m = st & (gap >= lo) & (gap < hi)
        key = f"{lo:g}_{hi:g}" if np.isfinite(hi) else f"{lo:g}_inf"
        out[f"gap_share_{key}"] = float(m.sum() / max(st.sum(), 1))
        out[f"gap_ratio_{key}"] = float(same[m].sum() / np.nansum(pe[m])) if m.sum() else np.nan
    return out


def info_budget(lab, cid, K, rng, n2_perms, reps_nc, reps_n3, prefix):
    a, b = sq.adjacent(lab, cid)
    out = {f"{prefix}_I": sq.mutual_info(a, b, K)}
    out[f"{prefix}_I_N1"] = float(np.mean([sq.mutual_info(*sq.adjacent(sq.shuffle_city(lab, rng), cid), K)
                                           for _ in range(5)]))
    n2 = [lab[p] for p in n2_perms[:10]]
    out[f"{prefix}_I_N2"] = float(np.mean([sq.mutual_info(*sq.adjacent(x, cid), K) for x in n2]))
    nc = [sq.shuffle_constrained(lab, cid, rng) for _ in range(reps_nc)]
    out[f"{prefix}_I_NC"] = float(np.mean([sq.mutual_info(*sq.adjacent(x, cid), K) for x in nc]))
    n3 = [sq.shuffle_doublet(lab, cid, rng) for _ in range(reps_n3)]
    # two steps apart
    out[f"{prefix}_I2"] = sq.mutual_info(*sq.adjacent(lab, cid, 2), K)
    out[f"{prefix}_I2_N2"] = float(np.mean([sq.mutual_info(*sq.adjacent(x, cid, 2), K) for x in n2]))
    out[f"{prefix}_I2_N3"] = float(np.mean([sq.mutual_info(*sq.adjacent(x, cid, 2), K) for x in n3]))
    out[f"{prefix}_I2_NC"] = float(np.mean([sq.mutual_info(*sq.adjacent(x, cid, 2), K) for x in nc]))
    # how much the constrained shuffle actually moved (share of sites with a new label)
    out[f"{prefix}_NC_moved"] = float(np.mean([(x != lab).mean() for x in nc]))
    return out, n2, nc, n3


def sequences(lab, cid, n2, nc, n3, prefix):
    out = {}
    for name, seqs in (("obs", [lab]), ("N2", n2[:3]), ("NC", nc), ("N3", n3)):
        out[f"{prefix}_runs3_{name}"] = float(np.mean([sq.runs_share(x, cid) for x in seqs]))
        for L in (3, 4, 5, 6):
            out[f"{prefix}_rep{L}_{name}"] = float(np.mean([sq.repeated_streets(x, cid, L) for x in seqs]))
    return out


def mixed_streets(S, lab2, lab1, cid, n2_perms):
    n_s = np.bincount(cid)
    d2 = pd.Series(lab2).groupby(cid).nunique().reindex(range(len(n_s)), fill_value=0).values
    top = (pd.DataFrame({"s": cid, "k": lab1}).groupby(["s", "k"]).size().groupby(level=0).max()
             .reindex(range(len(n_s)), fill_value=0).values)
    mixed = (n_s >= 4) & (d2 >= 3) & (top / np.maximum(n_s, 1) <= 0.6)
    keep = mixed[cid]
    out = {"mixed_share_streets_ge4": float(mixed.sum() / max((n_s >= 4).sum(), 1)),
           "mixed_share_sites": float(n_s[mixed].sum() / n_s.sum())}
    pair_in = keep[1:] & (cid[1:] == cid[:-1])
    for name, lab in (("l2", lab2), ("l1", lab1)):
        obs = float((lab[1:] == lab[:-1])[pair_in].sum())
        sims = [float((x[1:] == x[:-1])[pair_in].sum()) for x in (lab[p] for p in n2_perms)]
        m, sd = np.mean(sims), np.std(sims)
        out[f"mixed_{name}_same_obs"] = obs / max(pair_in.sum(), 1)
        out[f"mixed_{name}_same_N2"] = m / max(pair_in.sum(), 1)
        out[f"mixed_{name}_ratio"] = obs / m if m > 0 else np.nan
        out[f"mixed_{name}_z"] = (obs - m) / sd if sd > 0 else np.nan
    return out


def pair_table(lab, cid, cats, l1_of, n2_perms, K):
    O = sq.pair_counts(lab, cid, K).astype(float)
    E = sq.pair_expect_N2(lab, cid, K)
    S1 = np.zeros((K, K))
    S2 = np.zeros((K, K))
    for p in n2_perms:
        X = sq.pair_counts(lab[p], cid, K).astype(float)
        S1 += X
        S2 += X ** 2
    m = len(n2_perms)
    sd = np.sqrt(np.maximum(S2 / m - (S1 / m) ** 2, 0))
    iu = np.triu_indices(K)
    a, b = iu
    df = pd.DataFrame({"a": cats[a], "b": cats[b], "l1_a": l1_of[a], "l1_b": l1_of[b],
                       "O": O[iu], "E": E[iu], "sd": sd[iu]})
    df["z"] = (df.O - df.E) / df.sd.replace(0, np.nan)
    return df[df.E >= 1]


def roles(lab2, lab1, cid, cats2, l1_of, n2_perms, K):
    O = sq.position_types(lab2, lab1, cid, K)
    sims = np.stack([sq.position_types(lab2[p], lab1[p], cid, K) for p in n2_perms])
    M, SD = sims.mean(0), sims.std(0)
    rows = []
    for k in range(K):
        r = {"cat": cats2[k], "l1": l1_of[k], "interior": O[k].sum()}
        for j, t in enumerate(ROLE_TYPES):
            r[f"{t}_O"], r[f"{t}_E"] = O[k, j], M[k, j]
            r[f"{t}_z"] = (O[k, j] - M[k, j]) / SD[k, j] if SD[k, j] > 0 else np.nan
        rows.append(r)
    tot, totE = O.sum(0), M.sum(0)
    summ = {f"role_{t}_share_obs": float(tot[j] / max(tot.sum(), 1)) for j, t in enumerate(ROLE_TYPES)}
    summ.update({f"role_{t}_share_N2": float(totE[j] / max(totE.sum(), 1)) for j, t in enumerate(ROLE_TYPES)})
    return pd.DataFrame(rows), summ


def commercial_blocks(S):
    """Flanks of commercial blocks (non-commercial sites) and ends inside blocks."""
    cid = S.cid.values
    com = S.commercial.values
    brk = np.r_[True, (cid[1:] != cid[:-1]) | (com[1:] != com[:-1])]
    rid = np.cumsum(brk) - 1
    rlen = np.bincount(rid)
    block = com & (rlen[rid] >= 3)
    same_prev = np.r_[False, cid[1:] == cid[:-1]]
    same_next = np.r_[cid[:-1] == cid[1:], False]
    flank = np.zeros(len(S), bool)
    flank[1:] |= block[:-1] & same_prev[1:]
    flank[:-1] |= block[1:] & same_next[:-1]
    has_block = pd.Series(block).groupby(cid).any()
    nc = pd.DataFrame({"cid": cid, "l2": S.l2.values, "flank": flank})[(~com) & pd.Series(cid).map(has_block).values]
    g = nc.groupby("cid").agg(n=("flank", "size"), k=("flank", "sum"))
    g = g[(g.k > 0) & (g.k < g.n)]
    q = nc[nc.cid.isin(g.index)]
    t = (q.groupby(["cid", "l2"]).agg(na=("flank", "size"), o=("flank", "sum")).reset_index()
          .merge(g, left_on="cid", right_index=True))
    p = t.na / t.n
    t["E"] = t.na * t.k / t.n
    t["V"] = t.k * p * (1 - p) * (t.n - t.k) / (t.n - 1)
    fl = t.groupby("l2").agg(O=("o", "sum"), E=("E", "sum"), V=("V", "sum")).reset_index()
    B = pd.DataFrame({"rid": rid, "l2": S.l2.values})[block]
    B["pos"] = B.groupby("rid").cumcount()
    B["len"] = B.rid.map(pd.Series(rlen))
    B = B[B["len"] >= 4]
    B["end"] = (B.pos == 0) | (B.pos == B["len"] - 1)
    u = B.groupby(["rid", "l2"]).agg(na=("end", "size"), o=("end", "sum")).reset_index()
    u["n"] = u.rid.map(pd.Series(rlen))
    p = u.na / u.n
    u["E"] = u.na * 2 / u.n
    u["V"] = 2 * p * (1 - p) * (u.n - 2) / (u.n - 1)
    be = u.groupby("l2").agg(O=("o", "sum"), E=("E", "sum"), V=("V", "sum")).reset_index()
    summ = {"blocks": int((np.r_[True, rid[1:] != rid[:-1]] & block).sum()),
            "sites_in_blocks": float(block.mean())}
    return fl, be, summ


# ----------------------------------------------------------------------------- one city
def analyse_city(city, a):
    t0 = time.time()
    out_dir = os.path.join(run_dir(a), city)
    if os.path.exists(os.path.join(out_dir, "summary.json")) and not a.overwrite:
        return None
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng([a.seed, zlib.crc32(city.encode())])
    po = sq.load_pois(os.path.join(a.chains, a.config), city, drop=a.drop, min_conf=a.min_conf)
    summ = {"city": city, "config": a.config, "R": a.R, "drop": a.drop or "", "min_conf": a.min_conf or 0,
            "pois": len(po), "streets": int(po.cid.nunique())}
    summ.update(gap_bands(po))
    site, S = sq.make_sites(po, a.R)
    cid = S.cid.values
    lab2, cats2 = sq.codes(S.l2.values)
    l1_of_l2 = S.groupby("l2").l1.first().reindex(cats2).values
    lab1, cats1 = sq.codes(S.l1.values)
    K2, K1 = len(cats2), len(cats1)
    summ.update(sites=len(S), pois_per_site=len(po) / max(len(S), 1),
                share_pois_multi=float((np.bincount(site)[site] > 1).mean()))
    n2_perms = [np.lexsort((rng.random(len(S)), cid)) for _ in range(a.reps)]
    # like-with-like at site level
    for name, lab in (("l2", lab2), ("l1", lab1)):
        obs, npairs = sq.same_adjacent(lab, cid)
        e2, e1 = sq.expected_same_N2(lab, cid), sq.expected_same_N1(lab, cid)
        sims = [sq.same_adjacent(lab[p], cid)[0] for p in n2_perms]
        summ.update({f"{name}_pairs": npairs, f"{name}_same_obs": obs / max(npairs, 1),
                     f"{name}_same_N2": e2 / max(npairs, 1), f"{name}_same_N1": e1 / max(npairs, 1),
                     f"{name}_z_N2": (obs - e2) / (np.std(sims) or np.nan)})
    # information budget and longer sequences
    b2, n2_l2, nc_l2, n3_l2 = info_budget(lab2, cid, K2, rng, n2_perms, a.reps_nc, a.reps_n3, "l2")
    b1, _, _, _ = info_budget(lab1, cid, K1, rng, n2_perms, a.reps_nc, a.reps_n3, "l1")
    summ.update(b2)
    summ.update(b1)
    summ.update(sequences(lab2, cid, n2_l2, nc_l2, n3_l2, "l2"))
    summ.update(mixed_streets(S, lab2, lab1, cid, n2_perms))
    # pairs, roles, commercial blocks
    pair_table(lab2, cid, cats2, l1_of_l2, n2_perms, K2).to_csv(os.path.join(out_dir, "pairs_l2.csv"), index=False)
    pair_table(lab1, cid, cats1, cats1, n2_perms, K1).to_csv(os.path.join(out_dir, "pairs_l1.csv"), index=False)
    rl, rs = roles(lab2, lab1, cid, cats2, l1_of_l2, n2_perms, K2)
    rl.to_csv(os.path.join(out_dir, "roles.csv"), index=False)
    summ.update(rs)
    fl, be, bs = commercial_blocks(S)
    fl.to_csv(os.path.join(out_dir, "flanks.csv"), index=False)
    be.to_csv(os.path.join(out_dir, "block_ends.csv"), index=False)
    summ.update(bs)
    summ["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in summ.items()}, f)
    order = (summ["l2_I"] - summ["l2_I_N2"]) / max(summ["l2_I"] - summ["l2_I_N1"], 1e-12)
    print(f"{city}: {len(S):,} sites | same-label obs/N2 {summ['l2_same_obs'] / summ['l2_same_N2']:.2f}"
          f" | order share of information {order:.2f} | {summ['seconds']} s", flush=True)
    return summ


# ----------------------------------------------------------------------------- aggregate
def consistency(frames, key, min_E=5, min_cities=15):
    D = pd.concat(frames)
    D = D[D.E >= min_E].copy()
    D["ratio"] = D.O / D.E
    zc = "z" if "z" in D.columns else None
    if zc is None:
        D["z"] = (D.O - D.E) / np.sqrt(D["V"].replace(0, np.nan))
    g = D.groupby(key).agg(n=("city", "nunique"), O=("O", "sum"), E=("E", "sum"),
                           above=("ratio", lambda r: (r > 1).mean()),
                           z_gt2=("z", lambda z: (z > 2).mean()), z_lt2=("z", lambda z: (z < -2).mean()),
                           median_ratio=("ratio", "median")).reset_index()
    g["pooled_ratio"] = g.O / g.E
    return g[g.n >= min_cities]


def aggregate(a):
    rd = run_dir(a)
    cities = sorted(d for d in os.listdir(rd) if os.path.exists(os.path.join(rd, d, "summary.json")))
    rows = [json.load(open(os.path.join(rd, c, "summary.json"), encoding="utf-8")) for c in cities]
    S = pd.DataFrame(rows)
    S["continent"] = S.city.map(lambda c: REGION.get(c, ("?", "?"))[0])
    S["subregion"] = S.city.map(lambda c: REGION.get(c, ("?", "?"))[1])
    for lev in ("l2", "l1"):
        tot = S[f"{lev}_I"] - S[f"{lev}_I_N1"]
        S[f"{lev}_info_order_share"] = (S[f"{lev}_I"] - S[f"{lev}_I_N2"]) / tot
        S[f"{lev}_info_cross_share_of_order"] = (S[f"{lev}_I"] - S[f"{lev}_I_NC"]) / (S[f"{lev}_I"] - S[f"{lev}_I_N2"])
        S[f"{lev}_same_ratio_N2"] = S[f"{lev}_same_obs"] / S[f"{lev}_same_N2"]
        S[f"{lev}_same_ratio_N1"] = S[f"{lev}_same_obs"] / S[f"{lev}_same_N1"]
    S.to_csv(os.path.join(rd, "_summary_all.csv"), index=False)

    def load(name):
        return [pd.read_csv(os.path.join(rd, c, name)).assign(city=c) for c in cities
                if os.path.exists(os.path.join(rd, c, name))]
    def canonical(df):
        """One reading of every unordered pair: names in alphabetical order (cities differ in label order)."""
        sw = (df.a > df.b).values
        df.loc[sw, ["a", "b", "l1_a", "l1_b"]] = df.loc[sw, ["b", "a", "l1_b", "l1_a"]].values
        return df
    pairs = canonical(pd.concat(load("pairs_l2.csv"), ignore_index=True))
    pairs = pairs[(pairs.E >= 5) & pairs.z.notna()]
    pairs["lr"] = np.log2(np.maximum(pairs.O, 0.5) / pairs.E)
    pc = (pairs.groupby(["a", "b", "l1_a", "l1_b"])
               .agg(n=("city", "nunique"), z_gt2=("z", lambda z: (z > 2).mean()),
                    z_lt2=("z", lambda z: (z < -2).mean()), median_log2=("lr", "median")).reset_index())
    pc = pc[pc.n >= 15]
    pc.to_csv(os.path.join(rd, "_pairs_l2_consistency.csv"), index=False)
    p1 = canonical(pd.concat(load("pairs_l1.csv"), ignore_index=True))
    p1 = p1[(p1.E >= 5) & p1.z.notna()]
    p1["lr"] = np.log2(np.maximum(p1.O, 0.5) / p1.E)
    (p1.groupby(["a", "b"]).agg(n=("city", "nunique"), z_gt2=("z", lambda z: (z > 2).mean()),
                                z_lt2=("z", lambda z: (z < -2).mean()), median_log2=("lr", "median"))
       .reset_index().to_csv(os.path.join(rd, "_pairs_l1_matrix.csv"), index=False))
    R = pd.concat(load("roles.csv"))
    R = R[R.connector_E >= 5].copy()
    R["conn_ratio"] = R.connector_O / R.connector_E
    city_conn = R.groupby("city").apply(lambda d: d.connector_O.sum() / d.connector_E.sum())
    R["conn_rel"] = R.conn_ratio / R.city.map(city_conn)
    R["inside_ratio"] = R.inside_O / R.inside_E.replace(0, np.nan)
    rc = R.groupby(["cat", "l1"]).agg(n=("city", "nunique"), conn_rel=("conn_rel", "median"),
                                      conn_rel_above=("conn_rel", lambda r: (r > 1).mean()),
                                      inside_ratio=("inside_ratio", "median")).reset_index()
    rc[rc.n >= 15].to_csv(os.path.join(rd, "_roles_consistency.csv"), index=False)
    consistency(load("flanks.csv"), "l2").to_csv(os.path.join(rd, "_flanks_consistency.csv"), index=False)
    consistency(load("block_ends.csv"), "l2").to_csv(os.path.join(rd, "_block_ends_consistency.csv"), index=False)
    report(S, pc, rd)


def report(S, pc, rd):
    ok = S.l2_pairs > 2000
    q = lambda s: f"{s.median():.2f} ({s.quantile(.1):.2f}-{s.quantile(.9):.2f})"  # noqa: E731
    lines = [f"{len(S)} cities ({ok.sum()} with > 2000 neighbouring site pairs); run folder {rd}",
             f"POIs per site {S.pois_per_site.median():.2f}; POIs in multi-POI sites {S.share_pois_multi.median():.2f}",
             f"same-label neighbours obs/N2: L2 {q(S.l2_same_ratio_N2)}, z>2 in {(S.l2_z_N2 > 2).sum()}/{len(S)};"
             f" L1 {q(S.l1_same_ratio_N2)}, z>2 in {(S.l1_z_N2 > 2).sum()}/{len(S)}",
             f"order share of neighbour information: L2 {q(S.l2_info_order_share[ok])}; L1 {q(S.l1_info_order_share[ok])}",
             f"share of order information NOT kept by NC (cross-label arrangement): L2 {q(S.l2_info_cross_share_of_order[ok])};"
             f" L1 {q(S.l1_info_cross_share_of_order[ok])}",
             f"NC moved {S.l2_NC_moved.median():.2f} of sites (L2)",
             f"two-step information L2: obs {S.l2_I2.median():.4f}, N2 {S.l2_I2_N2.median():.4f},"
             f" NC {S.l2_I2_NC.median():.4f}, N3 {S.l2_I2_N3.median():.4f}",
             f"runs>=3 L2: obs {S.l2_runs3_obs.median():.3f}, N2 {S.l2_runs3_N2.median():.3f},"
             f" NC {S.l2_runs3_NC.median():.3f}, N3 {S.l2_runs3_N3.median():.3f}",
             f"mixed streets: {S.mixed_share_streets_ge4.median():.2f} of streets with >= 4 sites; inside them same-L1"
             f" obs/N2 {q(S.mixed_l1_ratio)}, z>2 in {(S.mixed_l1_z > 2).sum()}/{len(S)}"]
    for lo, hi in GAP_BANDS:
        key = f"{lo:g}_{hi:g}" if np.isfinite(hi) else f"{lo:g}_inf"
        lines.append(f"POI neighbours {key} m: share {S[f'gap_share_{key}'].median():.2f}, same-label obs/N2"
                     f" {S[f'gap_ratio_{key}'].median():.2f}")
    cr = pc[pc.a != pc.b]
    lines.append(f"cross-label pairs in >= 15 cities: {len(cr)}; attract (z>2) in >= half of cities"
                 f" {(cr.z_gt2 >= .5).sum()}; avoid {(cr.z_lt2 >= .5).sum()}")
    reg = S[ok].groupby("continent")[["l2_info_order_share", "l1_info_order_share", "l2_same_ratio_N2"]].median()
    lines.append(reg.round(2).to_string())
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(rd, "_report.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cities", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--chains", default="data/output/revision/chains")
    ap.add_argument("--config", default="main")
    ap.add_argument("--out", default="data/output/revision/sequence")
    ap.add_argument("--R", type=float, default=3.0, help="site radius in metres (0 = POI level)")
    ap.add_argument("--drop", choices=["l2_is_l1", "generic_leaf"], default=None)
    ap.add_argument("--min-conf", dest="min_conf", type=float, default=None)
    ap.add_argument("--reps", type=int, default=30, help="N2 shuffles")
    ap.add_argument("--reps-nc", dest="reps_nc", type=int, default=3)
    ap.add_argument("--reps-n3", dest="reps_n3", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--time-limit", dest="time_limit", type=float, default=None,
                    help="stop starting new cities after this many seconds")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a)
        return
    root = os.path.join(a.chains, a.config)
    cities = sorted(c for c in os.listdir(root) if c in REGION) if a.all else a.cities
    if not cities:
        sys.exit("Give city names or --all")
    t0 = time.time()
    for c in cities:
        if a.time_limit and time.time() - t0 > a.time_limit:
            print("time limit reached; re-run to continue", flush=True)
            break
        try:
            analyse_city(c, a)
        except Exception as e:
            print(f"FAILED {c}: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
