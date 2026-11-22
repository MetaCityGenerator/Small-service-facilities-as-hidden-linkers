"""
Step s21 - checks of the main results: positional error, reliability, data density, neighbour diversity.

A  Positional error and alternation. For sequences of the six letters, IX is the ratio of alternation
   (A-B-A-B, observed / N3) to hand-over (A-A-B-B, observed / N3), pooled over the 15 pairs of letters.
   IX is computed in all four-site windows and in windows whose three gaps are at least 5 m and 10 m.
   It is compared with a noise world: a pair-preserving shuffle (N3) of the observed letters, which has
   no structure beyond pairs, with Gaussian noise of 5 m or 10 m added to the positions of the sites and
   the streets sorted again. IX of the noise world shows how much alternation positional error alone makes.
B  The 15 city features of s13 computed from parts of a city's places:
   B1  split-half reliability: the streets of a city are split at random into two halves (twice), the
       features are computed on each half, and the correlation between halves across cities is corrected
       to full length (Spearman-Brown);
   B2  equal density: every city is thinned at random to the median density of places of the African
       cities (places per km of street with places), and the regional comparison is repeated;
   B3  rules of mixing pooled by region: observed and expected counts are summed over the cities of a
       region, with 95% intervals from resampling cities.
D  Neighbour diversity. For every category c, J_c = 1 - sum_d q_c(d)^2, where q_c(d) is the share of the
   neighbours of c in level-1 domain d (left and right neighbours pooled), against the observed share of
   interior sites of c whose two neighbours belong to different level-1 domains.

    python code/s21_checks.py                    all checks, every city with chains
    python code/s21_checks.py --only A D         some of them
    python code/s21_checks.py --workers 4        cities in parallel
    python code/s21_checks.py --quick            fewer shuffles (for a test run)

Reads  : data/output/revision/chains/main/<city>/ and, for B, data/output/revision/dialects/_features.csv
         (the cities kept in the regional comparison and their regions)
Writes : data/output/revision/checks/
           A_interleave_noise.csv       city, world (observed / noise_on_N3), noise_sd, min_gap, IX, n_alt
           B_features_halves_thinned.csv  one row per city and version (full, halfA, halfB, thinned)
           B1_reliability.csv, B2_thinned.csv, B3_region_pooled.csv
           D_join_prob.csv              c (category), mean (observed share), size, pred (J_c), city
"""
import argparse
import os
import sys
import zlib
from functools import partial
from math import comb
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seqlib as sq  # noqa: E402
import s10_local_diversity as ld  # noqa: E402
import s12_beyond_pairs as bp  # noqa: E402

A6 = 6
LETTERS = bp.LETTERS
GROUPS = {
    "link_commerce": ["convenience_store", "food_and_beverage_store", "casual_eatery",
                      "non_alcoholic_beverage_venue"],
    "link_personal": ["personal_or_beauty_service", "laundry_service", "technical_service"],
    "link_public": ["social_or_community_service", "civic_organization", "government_office",
                    "public_facility", "public_safety_service", "place_of_learning",
                    "educational_service", "library", "outpatient_care_facility",
                    "place_of_worship", "religious_organization"],
}
SORTING = ["like_street", "like_order", "like_order_share", "info_order", "local_div",
           "food_apart", "themed_share", "theme_block"]
MIXING = ["link_public", "link_personal", "link_commerce", "j2", "interleave", "inserts", "long_blocks"]
REGIONS = ["North America", "Europe", "East Asia", "South & SE Asia", "Latin America", "Africa"]
POOLED = ["interleave_log2", "inserts", "long_blocks", "link_public", "link_personal", "link_commerce"]


def letters(S):
    return S.l1.map(bp.L1_LETTER).fillna(5).astype(np.int64).values


# ----------------------------------------------------------------------------- A: positional error
def word_codes(lab, cid, x, k=4, min_gap=0.0):
    """Counts of the words of k consecutive sites (read in either direction), in windows whose gaps are
    all at least min_gap metres."""
    m = len(lab) - k + 1
    ok = cid[:m] == cid[k - 1:]
    if min_gap > 0:
        g = np.diff(x)
        for j in range(k - 1):
            ok &= g[j:j + m] >= min_gap
    idx = np.flatnonzero(ok)
    fwd = np.zeros(len(idx), np.int64)
    rev = np.zeros(len(idx), np.int64)
    for j in range(k):
        fwd = fwd * A6 + lab[idx + j]
        rev = rev * A6 + lab[idx + k - 1 - j]
    return np.bincount(np.minimum(fwd, rev), minlength=A6 ** k).astype(float)


def code(w):
    c = 0
    for ch in w:
        c = c * A6 + LETTERS.index(ch)
    r = 0
    for ch in reversed(w):
        r = r * A6 + LETTERS.index(ch)
    return min(c, r)


ALT4 = [code(a + b + a + b) for i, a in enumerate(LETTERS) for b in LETTERS[i + 1:]]
SW4 = [code(a + a + b + b) for i, a in enumerate(LETTERS) for b in LETTERS[i + 1:]]


def ix_stats(obs, n3):
    ra = obs[ALT4].sum() / n3[ALT4].sum()
    rs = obs[SW4].sum() / n3[SW4].sum()
    return ra, rs, ra / rs, obs[ALT4].sum(), obs[SW4].sum()


def ix_for(lab, cid, x, rng, gaps, reps):
    obs = {g: word_codes(lab, cid, x, min_gap=g) for g in gaps}
    n3 = {g: np.zeros(A6 ** 4) for g in gaps}
    for _ in range(reps):
        s = sq.shuffle_doublet(lab, cid, rng)
        for g in gaps:
            n3[g] += word_codes(s, cid, x, min_gap=g) / reps
    with np.errstate(divide="ignore", invalid="ignore"):
        return {g: ix_stats(obs[g], n3[g]) for g in gaps}


def jitter(lab, cid, x, sd, rng):
    xn = x + rng.normal(0, sd, len(x))
    o = np.lexsort((xn, cid))
    return lab[o], cid[o], xn[o]


def check_a(city, chains, reps=30, bases=4, gaps=(0.0, 5.0, 10.0)):
    rng = np.random.default_rng([7, zlib.crc32(city.encode())])
    po = sq.load_pois(chains, city)
    _, S = sq.make_sites(po, 3.0)
    cid = S.cid.values.astype(np.int64)
    x = S.x.values
    lab = letters(S)
    rows = []
    for g, (ra, rs, ix, na, ns) in ix_for(lab, cid, x, rng, gaps, reps).items():
        rows.append(dict(city=city, world="observed", base=0, noise_sd=0, min_gap=g, IX=ix, n_alt=na))
    for b in range(bases):
        base = sq.shuffle_doublet(lab, cid, rng)
        for sd in (0.0, 5.0, 10.0):
            l2, c2, x2 = jitter(base, cid, x, sd, rng) if sd > 0 else (base, cid, x)
            for g, (ra, rs, ix, na, ns) in ix_for(l2, c2, x2, rng, gaps, reps).items():
                rows.append(dict(city=city, world="noise_on_N3", base=b, noise_sd=sd, min_gap=g, IX=ix, n_alt=na))
    print("  A", city, flush=True)
    return rows


# ----------------------------------------------------------------------------- B: features of parts of a city
def sites_of(po, R=3.0):
    po = po.sort_values(["street_id", "pos", "poi_id"], kind="mergesort").reset_index(drop=True)
    po["cid"] = pd.factorize(po.street_id)[0].astype(np.int64)
    _, S = sq.make_sites(po, R)
    return S


def family_code_sets():
    alt, sw, ret = [], [], []
    for c in bp.canonical_codes(4, A6):
        a, b, c_, d = bp.word_name(int(c), 4, A6).split("-")
        if a == c_ and b == d and a != b:
            alt.append(c)
        if a == b and c_ == d and a != c_:
            sw.append(c)
    for c in bp.canonical_codes(3, A6):
        a, b, c_ = bp.word_name(int(c), 3, A6).split("-")
        if a == c_ and a != b:
            ret.append(c)
    return np.array(alt), np.array(sw), np.array(ret)


ALT, SW, RET = family_code_sets()


def features(S, rng, reps):
    """The 15 city features of s13 for a table of sites, with the counts behind the rules of mixing
    (columns n_*: observed and expected numbers, used for the regional pooling)."""
    f = {}
    cid = S.cid.values.astype(np.int64)
    n_sites = len(S)
    f["n_sites"] = n_sites
    if n_sites < 200:
        return f
    lab2, cats2 = sq.codes(S.l2.values)
    K2 = len(cats2)
    # like with like (s04)
    obs, _ = sq.same_adjacent(lab2, cid)
    e2 = sq.expected_same_N2(lab2, cid)
    e1 = sq.expected_same_N1(lab2, cid)
    if e2 > 0 and e1 > 0 and obs > 0:
        f["like_street"] = e2 / e1
        f["like_order"] = obs / e2
        f["like_order_share"] = np.log(obs / e2) / np.log(obs / e1)
    # share of neighbour information in order (s04)
    I = sq.mutual_info(*sq.adjacent(lab2, cid), K2)
    I1 = np.mean([sq.mutual_info(*sq.adjacent(sq.shuffle_city(lab2, rng), cid), K2) for _ in range(5)])
    I2 = np.mean([sq.mutual_info(*sq.adjacent(sq.shuffle_street(lab2, cid, rng), cid), K2) for _ in range(reps)])
    f["info_order"] = (I - I2) / (I - I1)
    # local diversity (s09, exact N2), level 2, windows of five sites
    lf = ld.log_factorials(int(np.bincount(cid).max()) + int(n_sites) + 10)
    old = ld.RS
    ld.RS = (5,)
    try:
        rows = ld.analyse_level(S, "l2", lf, rng, 0)
    finally:
        ld.RS = old
    r = [x for x in rows if x["sample"] == "common"]
    if r:
        f["local_div"] = 100 * (r[0]["D_obs"] - r[0]["D_N2"]) / r[0]["D_N2"]
        f["label_div"] = r[0]["D_N1"]
    # food next to business or civic (s12)
    let = letters(S)
    U = sq.pair_counts(let, cid, 6)
    E = sq.pair_expect_N2(let, cid, 6)
    F, B, C = 0, 2, 4
    o = U[F, B] + U[F, C]
    e = E[F, B] + E[F, C]
    if e >= 20:
        f["food_apart"] = o / e
    # themes (s08), level 2
    n_s = np.bincount(cid)
    big = n_s >= 5
    df = pd.DataFrame({"cid": cid, "lab": S.l2.values, "l1": S.l1.values})
    city_share = df.lab.value_counts(normalize=True)
    cnt = df.groupby(["cid", "lab"]).size().rename("c").reset_index()
    cnt["n"] = n_s[cnt.cid.values]
    cnt["share"] = cnt.c / cnt.n
    cnt["lq"] = cnt.share / cnt.lab.map(city_share).values
    generic = set(S.l1.unique())
    ok = (cnt.n >= 5) & (cnt.c >= 3) & (cnt.share >= 0.2) & (cnt.lq >= 3) & ~cnt.lab.isin(generic)
    th = cnt[ok].sort_values(["cid", "lq", "c"], ascending=[True, False, False]).drop_duplicates("cid")
    if big.sum() >= 20:
        f["themed_share"] = len(th) / big.sum()
    if len(th) >= 10:
        start = np.r_[0, np.cumsum(n_s)[:-1]]
        one, exp = 0.0, 0.0
        labs = S.l2.values
        for c_, lab_, n_, k_ in zip(th.cid.values, th.lab.values, th.n.values, th.c.values):
            seq = labs[start[c_]:start[c_] + n_] == lab_
            runs = int(np.sum(seq[1:] & ~seq[:-1]) + seq[0])
            one += runs == 1
            exp += (n_ - k_ + 1) / comb(int(n_), int(k_))
        f["theme_block"] = one / exp
    # sites between two functions (s10): the two neighbours belong to different level-1 domains
    dom, _ = sq.codes(S.l1.values)
    i = np.flatnonzero((cid[:-2] == cid[1:-1]) & (cid[1:-1] == cid[2:])) + 1
    l2v = S.l2.values
    obs_j = dom[i - 1] != dom[i + 1]
    perms = [sq.shuffle_street(np.arange(n_sites), cid, rng) for _ in range(reps)]
    for key, labs in GROUPS.items():
        tot_e = 0.0
        for p in perms:
            d2, l2s = dom[p], l2v[p]
            centre = np.isin(l2s[i], labs)
            tot_e += ((d2[i - 1] != d2[i + 1]) & centre).sum() / reps
        tot_o = (obs_j & np.isin(l2v[i], labs)).sum()
        f["n_" + key + "_obs"], f["n_" + key + "_exp"] = float(tot_o), float(tot_e)
        if tot_e >= 20:
            f[key] = tot_o / tot_e
    # beyond pairs (s11), six letters, against N3
    i3 = bp.triplets(cid)
    j2o = bp.j2(let, i3, 6)
    w4o, w3o, ro = bp.word_counts(let, cid, 4, 6), bp.word_counts(let, cid, 3, 6), bp.run_counts(let, cid, 6)
    j2n, w4n, w3n, rn = [], 0, 0, 0
    for _ in range(reps):
        s = sq.shuffle_doublet(let, cid, rng)
        j2n.append(bp.j2(s, i3, 6))
        w4n = w4n + bp.word_counts(s, cid, 4, 6) / reps
        w3n = w3n + bp.word_counts(s, cid, 3, 6) / reps
        rn = rn + bp.run_counts(s, cid, 6) / reps
    f["j2"] = j2o / np.mean(j2n) - 1
    f["n_alt_obs"], f["n_alt_exp"] = float(w4o[ALT].sum()), float(w4n[ALT].sum())
    f["n_sw_obs"], f["n_sw_exp"] = float(w4o[SW].sum()), float(w4n[SW].sum())
    f["n_inserts_obs"], f["n_inserts_exp"] = float(w3o[RET].sum()), float(w3n[RET].sum())
    f["n_long_blocks_obs"], f["n_long_blocks_exp"] = float(ro[:, 4:].sum()), float(rn[:, 4:].sum())
    if w4n[ALT].sum() >= 5 and w4n[SW].sum() >= 5:
        f["interleave"] = np.log2((w4o[ALT].sum() / w4n[ALT].sum()) / (w4o[SW].sum() / w4n[SW].sum()))
    if w3n[RET].sum() >= 5:
        f["inserts"] = w3o[RET].sum() / w3n[RET].sum()
    if rn[:, 4:].sum() >= 5:
        f["long_blocks"] = ro[:, 4:].sum() / rn[:, 4:].sum()
    return f


def density(po):
    """Places per km of street that holds at least one place."""
    return len(po) / (po.drop_duplicates("street_id").street_length_m.sum() / 1000)


def check_b(city, chains, target, reps=30):
    rng = np.random.default_rng([11, zlib.crc32(city.encode())])
    po = sq.load_pois(chains, city)
    d = density(po)
    rows = [dict(city=city, version="full", rep=0, density=d, keep=1.0, **features(sites_of(po), rng, reps))]
    streets = po.street_id.unique()
    for rep in range(2):
        half = set(rng.permutation(streets)[: len(streets) // 2])
        m = po.street_id.isin(half).values
        for h, sub in (("A", po[m]), ("B", po[~m])):
            rows.append(dict(city=city, version=f"half{h}", rep=rep, density=d, keep=1.0,
                             **features(sites_of(sub), rng, reps)))
    if target is not None:
        keep = min(1.0, target / d)
        for rep in range(2):
            sub = po[rng.random(len(po)) < keep]
            rows.append(dict(city=city, version="thinned", rep=rep, density=d, keep=keep,
                             **features(sites_of(sub), rng, reps)))
    print("  B", city, flush=True)
    return rows


def between_share(v, g):
    """Share of the variance of v that lies between the groups g."""
    ok = np.isfinite(v)
    v, g = v[ok], g[ok]
    tot = ((v - v.mean()) ** 2).sum()
    if tot <= 0:
        return np.nan
    return sum(len(v[g == k]) * (v[g == k].mean() - v.mean()) ** 2 for k in np.unique(g)) / tot


def perm_p(v, g, rng, reps):
    s = between_share(v, g)
    if not np.isfinite(s):
        return s, np.nan
    ok = np.isfinite(v)
    v, g = v[ok], g[ok]
    n = sum(between_share(v, rng.permutation(g)) >= s for _ in range(reps))
    return s, (n + 1) / (reps + 1)


def summarise_b(T, FEAT, out, perms=4999, boots=2000, seed=42):
    """B1, B2 and B3 from the table of features (one row per city and version)."""
    rng = np.random.default_rng(seed)
    keys = SORTING + MIXING
    group = FEAT.set_index("city").group
    full = T[T.version == "full"].set_index("city")
    g = group.reindex(full.index).values
    # B1: correlation between halves across cities, corrected to full length
    rows = []
    for k in keys:
        if k not in T:
            continue
        rs = []
        for rep in sorted(T[T.version == "halfA"].rep.unique()):
            a = T[(T.version == "halfA") & (T.rep == rep)].set_index("city")[k]
            b = T[(T.version == "halfB") & (T.rep == rep)].set_index("city")[k].reindex(a.index)
            ok = a.notna() & b.notna()
            if ok.sum() >= 3:
                rs.append(np.corrcoef(a[ok], b[ok])[0, 1])
        r = float(np.mean(rs)) if rs else np.nan
        agree = np.nan
        if k in FEAT:
            j = pd.concat([full[k], FEAT.set_index("city")[k].rename("ref")], axis=1).dropna()
            agree = np.corrcoef(j[k], j.ref)[0, 1] if len(j) >= 3 else np.nan
        share, p = perm_p(full[k].values.astype(float), g, rng, perms)
        rows.append(dict(feature=k, family="sorting" if k in SORTING else "mixing", half_r=round(r, 2),
                         reliability_full=round(2 * r / (1 + r), 2), agree_with_s14=round(agree, 3),
                         between_share=round(share, 2), between_p=p, n=int(full[k].notna().sum())))
    pd.DataFrame(rows).to_csv(os.path.join(out, "B1_reliability.csv"), index=False)
    # B2: regional medians with all places and after thinning to equal density
    rows = []
    thin = T[T.version == "thinned"].groupby("city")[[k for k in keys if k in T]].mean()
    for k in keys:
        if k not in T:
            continue
        for name, d in (("full", full[k]), ("thinned", thin[k].reindex(full.index) if len(thin) else None)):
            if d is None:
                continue
            gg = group.reindex(d.index)
            share, p = perm_p(d.values.astype(float), gg.values, rng, perms)
            rows.append(dict(feature=k, version=name, **{r_: round(d[gg == r_].median(), 3) for r_ in REGIONS},
                             share=round(share, 2), p=p))
    pd.DataFrame(rows).to_csv(os.path.join(out, "B2_thinned.csv"), index=False)
    # B3: rules of mixing pooled over the cities of a region, intervals from resampling cities
    def pooled(d, k):
        if k == "interleave_log2":
            return np.log2((d.n_alt_obs.sum() / d.n_alt_exp.sum()) / (d.n_sw_obs.sum() / d.n_sw_exp.sum()))
        return d[f"n_{k}_obs"].sum() / d[f"n_{k}_exp"].sum()
    rows = []
    if "n_alt_obs" in full:
        fl = full.assign(group=g)
        for name, d in [(r_, fl[fl.group == r_]) for r_ in REGIONS] + [("All", fl)]:
            if not len(d):
                continue
            for k in POOLED:
                with np.errstate(divide="ignore", invalid="ignore"):
                    bs = [pooled(d.iloc[rng.integers(0, len(d), len(d))], k) for _ in range(boots)]
                    rows.append(dict(region=name, n=len(d), feature=k, pooled=pooled(d, k),
                                     lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5)))
    pd.DataFrame(rows).to_csv(os.path.join(out, "B3_region_pooled.csv"), index=False)


# ----------------------------------------------------------------------------- D: neighbour diversity
def check_d(city, chains):
    S = sites_of(sq.load_pois(chains, city))
    cid = S.cid.values
    dom = pd.factorize(S.l1.values)[0]
    lab = S.l2.values
    i = np.flatnonzero((cid[:-2] == cid[1:-1]) & (cid[1:-1] == cid[2:])) + 1
    df = pd.DataFrame({"c": lab[i], "dl": dom[i - 1], "dr": dom[i + 1]})
    df["join"] = df.dl != df.dr
    nb = pd.concat([df[["c", "dl"]].rename(columns={"dl": "d"}), df[["c", "dr"]].rename(columns={"dr": "d"})])
    q = nb.groupby(["c", "d"]).size() / nb.groupby("c").size()
    pred = 1 - (q ** 2).groupby(level=0).sum()
    obs = df.groupby("c")["join"].agg(["mean", "size"])
    t = obs.join(pred.rename("pred"))
    t["city"] = city
    return t.reset_index()


def main():
    ap = argparse.ArgumentParser(description="Checks of the main results (positional error, reliability, density).")
    ap.add_argument("cities", nargs="*", help="default: every city with chains")
    ap.add_argument("--chains", default="data/output/revision/chains/main")
    ap.add_argument("--features", default="data/output/revision/dialects/_features.csv")
    ap.add_argument("--out", default="data/output/revision/checks")
    ap.add_argument("--only", nargs="+", default=["A", "B", "D"], choices=["A", "B", "D"])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--quick", action="store_true", help="fewer shuffles, permutations and resamples")
    a = ap.parse_args()
    cities = a.cities or sorted(c for c in os.listdir(a.chains)
                                if os.path.exists(os.path.join(a.chains, c, f"{c}_pois.parquet")))
    os.makedirs(a.out, exist_ok=True)
    reps = 5 if a.quick else 30
    pool = Pool(a.workers) if a.workers > 1 else None
    mapper = (lambda f, xs: pool.map(f, xs, chunksize=1)) if pool else (lambda f, xs: [f(x) for x in xs])
    if "A" in a.only:
        res = mapper(partial(check_a, chains=a.chains, reps=reps, bases=2 if a.quick else 4), cities)
        pd.DataFrame([r for rr in res for r in rr]).to_csv(os.path.join(a.out, "A_interleave_noise.csv"), index=False)
    if "D" in a.only:
        pd.concat([check_d(c, a.chains) for c in cities]).to_csv(os.path.join(a.out, "D_join_prob.csv"), index=False)
    if "B" in a.only:
        if not os.path.exists(a.features):
            sys.exit(f"{a.features} not found: run s14_regions.py first (it lists the cities of the regional comparison).")
        FEAT = pd.read_csv(a.features)
        kept = [c for c in (FEAT[FEAT.kept].city if "kept" in FEAT else FEAT.city) if c in cities]
        africa = FEAT[(FEAT.group == "Africa") & FEAT.city.isin(kept)].city.tolist()
        target = float(np.median([density(sq.load_pois(a.chains, c)) for c in africa])) if africa else None
        print("median density of the African cities (places per km of street with places):",
              None if target is None else round(target, 1), flush=True)
        res = mapper(partial(check_b, chains=a.chains, target=target, reps=reps), kept)
        T = pd.DataFrame([r for rr in res for r in rr]).assign(target=target)
        T.to_csv(os.path.join(a.out, "B_features_halves_thinned.csv"), index=False)
        if len(T):
            summarise_b(T, FEAT, a.out, perms=199 if a.quick else 4999, boots=200 if a.quick else 2000)
    if pool:
        pool.close()
    print("checks written to", a.out)


if __name__ == "__main__":
    main()
