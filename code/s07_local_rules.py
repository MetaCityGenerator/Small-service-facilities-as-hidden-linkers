"""
Step s07 - can a few local rules generate the order seen along streets?

Every street keeps its own set of sites (composition). Arrangements are drawn from a
maximum-entropy model with a log-weight of
    sum over neighbouring sites  J(a, b)   +   sum over sites  H(label, band)
where
    J(a, a) = Jd[a]                 same-label affinity (one parameter per level-2 label)
    J(a, b) = D[dom(a), dom(b)]     affinity between different labels, by the pair of their
                                    level-1 domains (related / incompatible functions)
    H(c, band)                      preference of label c for corner / near / mid-block
                                    (bands from Overture junctions, as in s06)
Models, each adding one kind of rule:
    M0  composition only (= N2)
    M1  + same-label affinity
    M2  + domain-pair affinity
    M3  + position (only when the raw segment file with connectors is available)
The parameters are fitted so that the model reproduces the observed counts of exactly
these statistics (same-label pairs per label, different-label pairs per domain pair,
sites per label and band), by Metropolis swaps within streets and log-ratio updates.

The test is on street features that are NOT fitted:
    runs3        share of streets (>= 3 sites) with a run of >= 3 same-label sites
    rep4, rep5   streets holding a 4- or 5-label sequence that recurs on another street
    blk_share    share of sites in commercial blocks (>= 3 consecutive shopping/food sites)
    blk_len      mean length of commercial blocks
    blk_long     share of commercial blocks with >= 5 sites
    dom_run      mean length of same-domain runs
    I2           information between sites two apart (bits)
    flank_enr    enrichment of entertainment, hotels and personal services next to blocks
    conv_end     convenience stores at the two ends of blocks, observed / expected
    th_runs      street themes (as s09: a label with >= 3 sites, >= 20 % of a street with
                 >= 5 sites and >= 3 times its city share): blocks of theme sites, summed
    th_one       themed streets whose theme sites form a single block
    th_end       mean endness |2u - 1| of theme sites (1 = at a street end)
    th_gate      themed streets whose first or last site is a theme site
    th_corner    theme sites within 15 m of a junction (with the raw segment file)
For each feature and model: reproduced = (model - M0) / (observed - M0).

Outputs per city in <out>/<config>/R<R>/<city>/: features.csv, fit.json.
Aggregate: _features_all.csv, _reproduced.csv and _report.txt.

Usage
  python code/s07_local_rules.py --all
  python code/s07_local_rules.py london tokyo
  python code/s07_local_rules.py --aggregate
"""
import argparse
import json
import os
import sys
import time
import types
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seqlib as sq  # noqa: E402
from regions import REGION  # noqa: E402

FLANK_SET = {"movie_theater", "nightlife_venue", "gaming_venue", "hotel",
             "personal_or_beauty_service", "laundry_service"}
FEATURES = ["runs3", "rep4", "rep5", "blk_share", "blk_len", "blk_long", "dom_run", "I2",
            "flank_enr", "conv_end", "th_runs", "th_one", "th_end", "th_gate", "th_corner"]


def theme_meta(S, lab, cats, cid, band, have_pos):
    """Street themes from composition only (fixed under every model, which keeps each
    street's set of sites), plus the fixed positions of the sites on their streets."""
    n_st = int(cid.max()) + 1
    n = np.bincount(cid, minlength=n_st)
    city_share = np.bincount(lab, minlength=len(cats)) / len(lab)
    pair = pd.DataFrame({"cid": cid, "lab": lab}).groupby(["cid", "lab"]).size().rename("c").reset_index()
    pair["n"] = n[pair.cid.values]
    pair["share"] = pair.c / pair.n
    pair["lq"] = pair.share / city_share[pair.lab.values]
    generic = np.isin(cats, S.l1.unique())
    ok = ((pair.n >= 5) & (pair.c >= 3) & (pair.share >= 0.2) & (pair.lq >= 3) &
          ~generic[pair.lab.values])
    th = (pair[ok].sort_values(["cid", "lq", "c"], ascending=[True, False, False])
                  .drop_duplicates("cid"))
    st_theme = np.full(n_st, -1, np.int64)
    st_theme[th.cid.values] = th.lab.values
    start = np.r_[0, np.cumsum(n)[:-1]]
    rank = np.arange(len(cid)) - start[cid]
    end = np.abs(2 * (rank + 0.5) / n[cid] - 1)
    return dict(st_theme=st_theme, rank=rank, n=n, end=end, band=band, have_pos=have_pos)


class Sampler:
    """Metropolis swaps within streets under the log-weight described above."""

    def __init__(self, cid, dom_of, band, K, Kd, rng, n_cap=120):
        self.cid, self.dom_of, self.band = cid, dom_of, band
        self.K, self.Kd, self.rng = K, Kd, rng
        self.N = len(cid)
        self.n_s = np.bincount(cid)
        self.start = np.r_[0, np.cumsum(self.n_s)[:-1]]
        self.streets = np.flatnonzero(self.n_s >= 2)
        self.cap = np.minimum(self.n_s[self.streets], n_cap)
        self.Jd = np.zeros(K)
        self.D = np.zeros((Kd, Kd))
        self.H = np.zeros((K, 3))
        self.use = {"diag": False, "dom": False, "pos": False}

    def J(self, a, b):
        out = np.zeros(len(a))
        if self.use["diag"]:
            out = np.where(a == b, self.Jd[a], out)
        if self.use["dom"]:
            out = np.where(a != b, self.D[self.dom_of[a], self.dom_of[b]], out)
        return out

    def run(self, lab, sweeps):
        if not (self.use["diag"] or self.use["dom"] or self.use["pos"]):
            return sq.shuffle_street(lab, self.cid, self.rng)
        N, rng = self.N, self.rng
        budget = sweeps * self.cap
        for t in range(int(budget.max())):
            act = self.streets[budget > t]
            lo = self.start[act]
            n = self.n_s[act]
            i = lo + rng.integers(0, n)
            j = lo + rng.integers(0, n)
            i, j = np.minimum(i, j), np.maximum(i, j)
            la, lb = lab[i], lab[j]
            m = la != lb
            i, j, la, lb, lo, hi = i[m], j[m], la[m], lb[m], lo[m], (lo + n - 1)[m]
            if not len(i):
                continue
            ds = np.zeros(len(i))
            for e, v in ((i - 1, i - 1 >= lo), (i, i + 1 <= hi), (j - 1, (j - 1 >= lo) & (j - 1 != i)),
                         (j, j + 1 <= hi)):
                p, q = np.clip(e, 0, N - 1), np.clip(e + 1, 0, N - 1)
                bp, bq = lab[p], lab[q]
                ap = np.where(p == i, lb, np.where(p == j, la, bp))
                aq = np.where(q == i, lb, np.where(q == j, la, bq))
                ds += np.where(v, self.J(ap, aq) - self.J(bp, bq), 0.0)
            if self.use["pos"]:
                bi, bj = self.band[i], self.band[j]
                ds += self.H[lb, bi] + self.H[la, bj] - self.H[la, bi] - self.H[lb, bj]
            acc = rng.random(len(i)) < np.exp(np.clip(ds, -50, 50))
            ii, jj = i[acc], j[acc]
            lab[ii], lab[jj] = lab[jj], lab[ii]
        return lab

    def stats(self, lab):
        a, b = sq.adjacent(lab, self.cid)
        same = a == b
        S = np.bincount(a[same], minlength=self.K).astype(float)
        da, db = self.dom_of[a[~same]], self.dom_of[b[~same]]
        C = np.bincount(np.minimum(da, db) * self.Kd + np.maximum(da, db),
                        minlength=self.Kd * self.Kd).reshape(self.Kd, self.Kd).astype(float)
        B = np.bincount(lab * 3 + self.band, minlength=self.K * 3).reshape(self.K, 3).astype(float)
        return S, C, B

    def fit(self, lab_obs, lab, rounds, sweeps, eta=0.5):
        So, Co, Bo = self.stats(lab_obs)
        hist = []
        for r in range(rounds):
            lab = self.run(lab, sweeps)
            Sm, Cm, Bm = self.stats(lab)
            err = []
            if self.use["diag"]:
                g = np.log((So + 0.5) / (Sm + 0.5))
                self.Jd += eta * g
                err.append(np.abs(g[So >= 20]).max() if (So >= 20).any() else 0)
            if self.use["dom"]:
                g = np.log((Co + 0.5) / (Cm + 0.5))
                g = np.triu(g) + np.triu(g, 1).T
                self.D += eta * g
                err.append(np.abs(np.triu(g)[np.triu(Co) >= 20]).max() if (np.triu(Co) >= 20).any() else 0)
            if self.use["pos"]:
                g = np.log((Bo + 0.5) / (Bm + 0.5))
                self.H += eta * (g - g.mean(1, keepdims=True))
                err.append(np.abs(g[Bo >= 20]).max() if (Bo >= 20).any() else 0)
            hist.append(float(max(err)) if err else 0.0)
        return lab, hist


def features(lab, meta, cid, dom_of, cats, K):
    """Street features of one arrangement (labels in street order)."""
    f = {"runs3": sq.runs_share(lab, cid), "rep4": sq.repeated_streets(lab, cid, 4),
         "rep5": sq.repeated_streets(lab, cid, 5),
         "I2": sq.mutual_info(*sq.adjacent(lab, cid, 2), K)}
    dom = dom_of[lab]
    new = np.r_[True, (cid[1:] != cid[:-1]) | (dom[1:] != dom[:-1])]
    f["dom_run"] = float(len(dom) / new.sum())
    com = meta.commercial_of[lab]
    brk = np.r_[True, (cid[1:] != cid[:-1]) | (com[1:] != com[:-1])]
    rid = np.cumsum(brk) - 1
    rlen = np.bincount(rid)
    block = com & (rlen[rid] >= 3)
    f["blk_share"] = float(block.mean())
    starts = np.flatnonzero(brk & block)
    lens = rlen[rid[starts]]
    f["blk_len"] = float(lens.mean()) if len(lens) else np.nan
    f["blk_long"] = float((lens >= 5).mean()) if len(lens) else np.nan
    # flanks: non-commercial sites next to a block vs other non-commercial sites (same streets)
    prev_same = np.r_[False, cid[1:] == cid[:-1]]
    next_same = np.r_[cid[:-1] == cid[1:], False]
    flank = np.zeros(len(lab), bool)
    flank[1:] |= block[:-1] & prev_same[1:]
    flank[:-1] |= block[1:] & next_same[:-1]
    has = np.bincount(cid, weights=block.astype(float)) > 0
    pool = (~com) & has[cid]
    inset = meta.flank_of[lab]
    a = inset[pool & flank].mean() if (pool & flank).any() else np.nan
    b = inset[pool & ~flank].mean() if (pool & ~flank).any() else np.nan
    f["flank_enr"] = float(a / b) if b and b > 0 else np.nan
    # convenience stores at block ends (blocks of >= 4 sites)
    pos = np.arange(len(lab)) - np.maximum.accumulate(np.where(brk, np.arange(len(lab)), 0))
    L = rlen[rid]
    inb = block & (L >= 4)
    end = inb & ((pos == 0) | (pos == L - 1))
    conv = meta.conv_of[lab]
    o = (conv & end).sum()
    e = (conv[inb] * 2.0 / L[inb]).sum()
    f["conv_end"] = float(o / e) if e > 0 else np.nan
    # street themes: blocks, single block, endness, gateway, corner
    st = meta.st_theme
    th = st[cid]
    is_t = (th >= 0) & (lab == th)
    first = is_t & ~np.r_[False, is_t[:-1] & (cid[1:] == cid[:-1])]
    themed = st >= 0
    runs_per = np.bincount(cid[first], minlength=len(st))
    f["th_runs"] = float(runs_per[themed].sum())
    f["th_one"] = float((runs_per[themed] == 1).sum())
    f["th_end"] = float(meta.end[is_t].mean()) if is_t.any() else np.nan
    at_end = is_t & ((meta.rank == 0) | (meta.rank == meta.n[cid] - 1))
    f["th_gate"] = float((np.bincount(cid[at_end], minlength=len(st))[themed] > 0).sum())
    f["th_corner"] = float((is_t & (meta.band == 0)).sum()) if meta.have_pos else np.nan
    return f


def analyse_city(city, a):
    out_dir = os.path.join(a.out, a.config, f"R{a.R:g}", city)
    if os.path.exists(os.path.join(out_dir, "features.csv")) and not a.overwrite:
        return
    t0 = time.time()
    rng = np.random.default_rng([a.seed, zlib.crc32(city.encode())])
    po = sq.load_pois(os.path.join(a.chains, a.config), city)
    _, S = sq.make_sites(po, a.R)
    cid = S.cid.values
    lab, cats = sq.codes(S.l2.values)
    K = len(cats)
    l1_of = S.groupby("l2").l1.first().reindex(cats).values
    dom_of, doms = sq.codes(l1_of)
    Kd = len(doms)
    meta = types.SimpleNamespace(commercial_of=np.isin(l1_of, list(sq.COMMERCIAL_L1)),
                                 flank_of=np.isin(cats, list(FLANK_SET)),
                                 conv_of=cats == "convenience_store")
    # position bands from junctions (s06), when the raw segment file is there
    band = np.full(len(S), 2, np.int64)
    have_pos = False
    seg_path = os.path.join(a.input, city, f"{city}_segment.geoparquet")
    if os.path.exists(seg_path) and not a.no_pos:
        import s06_junctions as rj
        jn, _ = rj.junctions(seg_path)
        L = po.groupby("cid").street_length_m.first()
        Ls = S.cid.map(L).values
        d = rj.distance_to_junction(S.street_id.values, S.x.values / np.where(Ls > 0, Ls, np.nan), Ls, jn)
        band = rj.band_of(d, 15.0, 30.0).astype(np.int64)
        have_pos = True
    for k, v in theme_meta(S, lab, cats, cid, band, have_pos).items():
        setattr(meta, k, v)
    rows, fit = [], {"city": city, "sites": len(S), "K": K, "Kd": Kd, "have_pos": have_pos,
                     "themed_streets": int((meta.st_theme >= 0).sum())}
    obs = features(lab, meta, cid, dom_of, cats, K)
    rows.append({"model": "observed", **obs})
    smp = Sampler(cid, dom_of, band, K, Kd, rng, n_cap=a.n_cap)
    m0 = [features(sq.shuffle_street(lab, cid, rng), meta, cid, dom_of, cats, K) for _ in range(a.samples)]
    rows.append({"model": "M0", **pd.DataFrame(m0).mean().to_dict()})
    cur = sq.shuffle_street(lab, cid, rng)
    steps = [("M1", ["diag"]), ("M2", ["diag", "dom"])] + ([("M3", ["diag", "dom", "pos"])] if have_pos else [])
    for name, rules in steps:
        for r in rules:
            smp.use[r] = True
        cur, hist = smp.fit(lab, cur, a.rounds, a.sweeps)
        fit[f"{name}_fit_maxlogerr"] = hist[-3:]
        samp = []
        for _ in range(a.samples):
            cur = smp.run(cur, a.sweeps)
            samp.append(features(cur, meta, cid, dom_of, cats, K))
        rows.append({"model": name, **pd.DataFrame(samp).mean().to_dict()})
        print(f"  {city} {name} fitted ({time.time() - t0:.0f} s; last max |log error| {hist[-1]:.2f})", flush=True)
    fit["Jd_median"] = float(np.median(smp.Jd[np.bincount(lab, minlength=K) >= 20])) if (np.bincount(lab) >= 20).any() else np.nan
    fit["D"] = {f"{doms[i]}|{doms[j]}": float(smp.D[i, j]) for i in range(Kd) for j in range(i, Kd)}
    if have_pos:
        fit["H_corner"] = {str(cats[k]): float(smp.H[k, 0] - smp.H[k, 2]) for k in range(K)
                           if np.bincount(lab, minlength=K)[k] >= 50}
    fit["seconds"] = round(time.time() - t0, 1)
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "features.csv"), index=False)
    with open(os.path.join(out_dir, "fit.json"), "w", encoding="utf-8") as f:
        json.dump(fit, f)
    print(f"{city}: done in {fit['seconds']} s", flush=True)


def aggregate(a):
    rd = os.path.join(a.out, a.config, f"R{a.R:g}")
    cities = sorted(c for c in os.listdir(rd) if os.path.exists(os.path.join(rd, c, "features.csv")))
    F = pd.concat([pd.read_csv(os.path.join(rd, c, "features.csv")).assign(city=c) for c in cities])
    F.to_csv(os.path.join(rd, "_features_all.csv"), index=False)
    sites = {c: json.load(open(os.path.join(rd, c, "fit.json"), encoding="utf-8"))["sites"] for c in cities}
    rows = []
    for c in cities:
        d = F[F.city == c].set_index("model")
        if "M0" not in d.index:
            continue
        for m in ("M1", "M2", "M3"):
            if m not in d.index:
                continue
            for f in FEATURES:
                ex = d.loc["observed", f] - d.loc["M0", f]
                rows.append({"city": c, "model": m, "feature": f, "excess": ex, "sites": sites[c],
                             "reproduced": (d.loc[m, f] - d.loc["M0", f]) / ex if abs(ex) > 1e-9 else np.nan})
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(rd, "_reproduced.csv"), index=False)
    big = R[R.sites >= 10000]
    tab = big.groupby(["feature", "model"]).reproduced.median().unstack("model")
    sign = F[F.model.isin(["observed", "M0"])].pivot_table(index="city", columns="model", values=FEATURES)
    pos = {f: int((sign[f]["observed"] > sign[f]["M0"]).sum()) for f in FEATURES}
    tab["obs>M0 cities"] = pd.Series(pos)
    txt = (f"{len(cities)} cities ({big.city.nunique()} with >= 10,000 sites); median share of the observed"
           f" excess over M0 reproduced by each model:\n" + tab.reindex(FEATURES).round(2).to_string())
    print(txt)
    with open(os.path.join(rd, "_report.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cities", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--input", default="data/input/city_v2")
    ap.add_argument("--chains", default="data/output/revision/chains")
    ap.add_argument("--config", default="main")
    ap.add_argument("--out", default="data/output/revision/generative")
    ap.add_argument("--R", type=float, default=3.0)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--sweeps", type=int, default=3)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--n-cap", dest="n_cap", type=int, default=120)
    ap.add_argument("--no-pos", dest="no_pos", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--time-limit", dest="time_limit", type=float, default=None)
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a)
        return
    root = os.path.join(a.chains, a.config)
    cities = sorted(c for c in os.listdir(root) if c in REGION) if a.all else a.cities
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
