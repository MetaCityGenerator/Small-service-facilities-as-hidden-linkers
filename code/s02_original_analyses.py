"""
Step s02 - street-length diagnostics, null models, normalised diversity
and frequency-controlled bridging scores.

Addresses
  R1-7 / R1-8  chain length vs street length; power-law claim
  R1-9         length-normalised diversity
  R3           'catalyst' -> is bridging more than an effect of frequency?

Inputs: output of s01_build_chains.py  (<chains_root>/<config>/<city>/...)
Outputs: <out>/<config>/<city>/  (CSV files, small)

Definitions
  chain           ordered list of POI categories on one street segment
  pattern (L)     L consecutive categories within a chain (an L-gram)
  repeated        a pattern found on >= 2 different street segments
  F(L)            sum over repeated patterns of the number of segments containing it
                  (this is the quantity whose decay with L was fitted in the
                   original submission)
  W(L)            number of L-windows available = sum_chains max(0, n - L + 1);
                  depends only on the distribution of chain lengths

Null models (both keep every street's number of POIs, hence W(L), fixed)
  N1 'shuffle_city'   categories permuted across all POIs of the city
                      (keeps citywide category frequencies; destroys
                       composition of streets and order)
  N2 'shuffle_street' categories permuted within each street
                      (keeps each street's composition; destroys order only)

Usage
  python code/s02_original_analyses.py --chains data/output/revision/chains --config main \
         --taxonomy data/input/overture_categories.csv --reps 50 london amsterdam
"""
from __future__ import annotations

import argparse
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import json
import os
import time

import networkx as nx
import numpy as np
import pandas as pd

L_RANGE = list(range(3, 11))
MIN_FREQ = 2
P_HASH = np.uint64(1000003)


# --------------------------------------------------------------------------
# Taxonomy
# --------------------------------------------------------------------------
def load_taxonomy(path: str) -> dict:
    hier = {}
    with open(path, encoding="utf-8-sig") as f:
        next(f)
        for line in f:
            if ";" not in line:
                continue
            code, tax = line.strip().split(";", 1)
            hier[code.strip()] = [t.strip() for t in tax.strip().strip("[]").split(",")]
    return hier


def to_level(cat: str, hier: dict, level: int) -> str:
    h = hier.get(cat)
    if h is None:
        return cat
    return h[level - 1] if level <= len(h) else h[-1]


# --------------------------------------------------------------------------
# Chains -> integer arrays
# --------------------------------------------------------------------------
def load_chains(chains_root, config, city, hier, level):
    d = os.path.join(chains_root, config, city)
    ch = pd.read_parquet(os.path.join(d, f"{city}_chains.parquet"))
    seg = pd.read_parquet(os.path.join(d, f"{city}_segments.parquet"))
    col = f"l{level}_chain"
    if col in ch.columns:                       # labels resolved in r01 (both Overture schemas)
        toks = ch[col].str.split("|")
        flat = [c for t in toks for c in t]
    else:                                       # older chain files: map with the category CSV
        toks = ch["categories_chain"].str.split("|")
        flat = [to_level(c, hier, level) for t in toks for c in t]
    lens = toks.str.len().values
    codes, vocab = pd.factorize(pd.Series(flat))
    seq = codes.astype(np.int64)
    cid = np.repeat(np.arange(len(ch)), lens)
    return ch, seg, seq, cid, lens, np.asarray(vocab)


# --------------------------------------------------------------------------
# Repeated-pattern counts F(L)
# --------------------------------------------------------------------------
def pattern_counts(seq, cid, L_range=L_RANGE, min_freq=MIN_FREQ):
    """Return dict L -> (F, n_patterns, W)."""
    out = {}
    s = seq.astype(np.uint64) + np.uint64(1)
    n = len(seq)
    for L in L_range:
        if n < L:
            out[L] = (0, 0, 0)
            continue
        m = n - L + 1
        valid = cid[:m] == cid[L - 1:]
        W = int(valid.sum())
        if W == 0:
            out[L] = (0, 0, 0)
            continue
        h = np.zeros(m, dtype=np.uint64)
        for j in range(L):
            h = h * P_HASH + s[j:j + m]
        h = h[valid]
        c = cid[:m][valid]
        # distinct (pattern, chain) pairs
        order = np.lexsort((c, h))
        h, c = h[order], c[order]
        keep = np.ones(len(h), bool)
        keep[1:] = (h[1:] != h[:-1]) | (c[1:] != c[:-1])
        h = h[keep]
        _, cnt = np.unique(h, return_counts=True)
        rep = cnt >= min_freq
        out[L] = (int(cnt[rep].sum()), int(rep.sum()), W)
    return out


def shuffle_city(seq, cid, rng):
    return rng.permutation(seq)


def shuffle_street(seq, cid, rng):
    order = np.lexsort((rng.random(len(seq)), cid))
    return seq[order]


def bootstrap_streets(seq, cid, lens, rng, frac=0.8):
    """Subsample whole streets WITHOUT replacement (m-out-of-n subsampling).

    Resampling with replacement is not valid here: a duplicated street makes every
    one of its patterns count as 'found on two segments', which inflates F(L) for
    long L. Subsampling 80% of streets gives the sampling variability of the decay
    exponent at 80% of the sample size."""
    k0 = len(lens)
    k = max(int(frac * k0), 1)
    pick = np.sort(rng.choice(k0, k, replace=False))
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    idx = np.concatenate([np.arange(starts[i], starts[i] + lens[i]) for i in pick])
    new_cid = np.repeat(np.arange(k), lens[pick])
    return seq[idx], new_cid


# --------------------------------------------------------------------------
# Decay-curve fits on relative frequencies p(L) = F(L) / sum F
# --------------------------------------------------------------------------
def fit_decay(F: np.ndarray, L=np.array(L_RANGE, float)):
    ok = F > 0
    if ok.sum() < 3:
        return dict(alpha=np.nan, r2_pl=np.nan, lam=np.nan, r2_exp=np.nan,
                    aic_pl=np.nan, aic_exp=np.nan)
    p = F[ok] / F[ok].sum()
    y = np.log(p)
    res = {}
    for name, x in (("pl", np.log(L[ok])), ("exp", L[ok])):
        A = np.vstack([np.ones_like(x), x]).T
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        yhat = A @ coef
        sse = float(((y - yhat) ** 2).sum())
        sst = float(((y - y.mean()) ** 2).sum())
        nn = len(y)
        res[name] = (-coef[1], 1 - sse / sst, nn * np.log(sse / nn + 1e-300) + 4)
    return dict(alpha=res["pl"][0], r2_pl=res["pl"][1], aic_pl=res["pl"][2],
                lam=res["exp"][0], r2_exp=res["exp"][1], aic_exp=res["exp"][2])


# --------------------------------------------------------------------------
# Diversity per street
# --------------------------------------------------------------------------
def street_diversity(seq, cid, nchains):
    """Return arrays n, S (richness), H (Shannon, nats) per chain."""
    df = pd.DataFrame({"c": cid, "t": seq})
    cnt = df.groupby(["c", "t"]).size().rename("k").reset_index()
    n = np.bincount(cid, minlength=nchains)
    cnt["p"] = cnt["k"] / n[cnt["c"].values]
    cnt["h"] = -cnt["p"] * np.log(cnt["p"])
    H = np.bincount(cnt["c"], weights=cnt["h"], minlength=nchains)
    S = np.bincount(cnt["c"], minlength=nchains)
    return n, S, H


N_BINS = [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 10), (11, 20), (21, 10 ** 9)]


def diversity_by_bin(n, S, H):
    rows = []
    with np.errstate(divide="ignore", invalid="ignore"):
        J = np.where(S >= 2, H / np.log(S), np.nan)          # Pielou evenness
        Hn = np.where(n >= 2, H / np.log(n), np.nan)          # H relative to its max for n POIs
        R = S / n                                             # richness per POI
    for lo, hi in N_BINS:
        m = (n >= lo) & (n <= hi)
        rows.append(dict(bin=f"{lo}-{hi}" if hi < 10 ** 9 else f">={lo}", n_streets=int(m.sum()),
                         H=np.nanmean(H[m]) if m.any() else np.nan,
                         S=np.nanmean(S[m]) if m.any() else np.nan,
                         J=np.nanmean(J[m]) if m.any() else np.nan,
                         H_over_lnn=np.nanmean(Hn[m]) if m.any() else np.nan,
                         S_over_n=np.nanmean(R[m]) if m.any() else np.nan))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Adjacency network and bridging
# --------------------------------------------------------------------------
def adjacency_graph(seq, cid, vocab):
    m = cid[:-1] == cid[1:]
    a, b = seq[:-1][m], seq[1:][m]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    keep = lo != hi                       # self-loops carry no bridging information
    pairs = pd.DataFrame({"u": lo[keep], "v": hi[keep]}).value_counts().reset_index(name="w")
    G = nx.Graph()
    G.add_nodes_from(range(len(vocab)))
    for u, v, w in pairs.itertuples(index=False):
        G.add_edge(int(u), int(v), weight=float(w), dist=1.0 / float(w))
    return G


def bridging_metrics(G, k_sample=None, seed=0):
    bc = nx.betweenness_centrality(G, k=k_sample, seed=seed)                 # as in v1
    bcw = nx.betweenness_centrality(G, k=k_sample, weight="dist", seed=seed)  # weighted
    deg = dict(G.degree())
    strength = dict(G.degree(weight="weight"))
    return bc, bcw, deg, strength


# --------------------------------------------------------------------------
# Main per-city routine
# --------------------------------------------------------------------------
def analyse_city(city, a, hier):
    t0 = time.time()
    out = os.path.join(a.out, a.config, city)
    os.makedirs(out, exist_ok=True)
    ch, seg, seq, cid, lens, vocab = load_chains(a.chains, a.config, city, hier, a.level)
    rng = np.random.default_rng(a.seed)
    summary = {"city": city, "config": a.config, "level": a.level,
               "n_segments": int(len(seg)), "n_chains": int(len(ch)),
               "n_poi": int(len(seq)), "n_types": int(len(vocab))}

    # ---------- E1(a) street length vs number of POIs
    s_all = seg
    s_ne = seg[seg["n_poi"] > 0]
    summary.update({
        "seglen_median_m": float(s_all["street_length_m"].median()),
        "seglen_p90_m": float(s_all["street_length_m"].quantile(0.9)),
        "share_segments_with_poi": float((s_all["n_poi"] > 0).mean()),
        "npoi_median_nonempty": float(s_ne["n_poi"].median()),
        "share_nonempty_n_ge3": float((s_ne["n_poi"] >= 3).mean()),
        "share_nonempty_n_3to10": float(s_ne["n_poi"].between(3, 10).mean()),
        "spearman_len_npoi_all": float(s_all["street_length_m"].corr(s_all["n_poi"], method="spearman")),
        "spearman_len_npoi_nonempty": float(s_ne["street_length_m"].corr(s_ne["n_poi"], method="spearman")),
        "poi_per_100m_median_nonempty": float((100 * s_ne["n_poi"] / s_ne["street_length_m"].clip(lower=1)).median()),
    })
    # log-binned histograms for plotting
    bins = np.logspace(0, 4, 41)
    hist_len, _ = np.histogram(s_all["street_length_m"].clip(1, 9999), bins=bins)
    nb = np.arange(1, max(int(s_ne["n_poi"].max()), 1) + 2)
    hist_n, _ = np.histogram(s_ne["n_poi"], bins=nb)
    pd.DataFrame({"bin_left_m": bins[:-1], "bin_right_m": bins[1:], "count": hist_len}) \
      .to_csv(os.path.join(out, "e1a_segment_length_hist.csv"), index=False)
    pd.DataFrame({"n_poi": nb[:-1], "count": hist_n}) \
      .to_csv(os.path.join(out, "e1a_npoi_hist.csv"), index=False)
    # n_poi by length decile
    q = pd.qcut(s_all["street_length_m"], 10, duplicates="drop")
    s_all.groupby(q, observed=True)["n_poi"].agg(["mean", "median", "count"]) \
         .to_csv(os.path.join(out, "e1a_npoi_by_length_decile.csv"))

    # ---------- E1(b) repeated-pattern decay: observed vs null
    obs = pattern_counts(seq, cid)
    rows = [dict(model="observed", rep=0, L=L, F=v[0], n_patterns=v[1], W=v[2]) for L, v in obs.items()]
    for model, fn in (("shuffle_city", shuffle_city), ("shuffle_street", shuffle_street)):
        for r in range(a.reps):
            pc = pattern_counts(fn(seq, cid, rng), cid)
            rows += [dict(model=model, rep=r + 1, L=L, F=v[0], n_patterns=v[1], W=v[2]) for L, v in pc.items()]
    for b in range(a.boot):
        bs, bc = bootstrap_streets(seq, cid, lens, rng)
        pc = pattern_counts(bs, bc)
        rows += [dict(model="subsample80", rep=b + 1, L=L, F=v[0], n_patterns=v[1], W=v[2]) for L, v in pc.items()]
    pat = pd.DataFrame(rows)
    pat.to_csv(os.path.join(out, "e1b_pattern_counts.csv"), index=False)

    # fits for observed, each null replicate and bootstrap replicate
    fits = []
    for (model, rep), g in pat.groupby(["model", "rep"]):
        f = fit_decay(g.sort_values("L")["F"].values.astype(float))
        f.update(model=model, rep=rep)
        fits.append(f)
    fits = pd.DataFrame(fits)
    fits.to_csv(os.path.join(out, "e1b_decay_fits.csv"), index=False)

    # excess over nulls per L
    exc = []
    o = pat[pat.model == "observed"].set_index("L")
    for model in ("shuffle_city", "shuffle_street"):
        g = pat[pat.model == model].groupby("L")["F"]
        mu, sd = g.mean(), g.std(ddof=1)
        for L in L_RANGE:
            exc.append(dict(null=model, L=L, F_obs=o.loc[L, "F"], F_null_mean=mu[L], F_null_sd=sd[L],
                            ratio=o.loc[L, "F"] / mu[L] if mu[L] > 0 else np.nan,
                            z=(o.loc[L, "F"] - mu[L]) / sd[L] if sd[L] > 0 else np.nan))
    exc = pd.DataFrame(exc)
    exc.to_csv(os.path.join(out, "e1b_excess_over_null.csv"), index=False)
    fo = fits[fits.model == "observed"].iloc[0]
    for model in ("shuffle_city", "shuffle_street", "subsample80"):
        fm = fits[fits.model == model]["alpha"]
        if len(fm):
            summary[f"alpha_{model}_mean"] = float(fm.mean())
            summary[f"alpha_{model}_lo"] = float(fm.quantile(0.025))
            summary[f"alpha_{model}_hi"] = float(fm.quantile(0.975))
    summary.update({"alpha_observed": float(fo["alpha"]), "r2_powerlaw_observed": float(fo["r2_pl"]),
                    "r2_exponential_observed": float(fo["r2_exp"]),
                    "aic_powerlaw_minus_exp": float(fo["aic_pl"] - fo["aic_exp"])})
    for model in ("shuffle_city", "shuffle_street"):
        e = exc[exc.null == model].set_index("L")
        summary[f"excess_ratio_L3_{model}"] = float(e.loc[3, "ratio"])
        summary[f"excess_ratio_L6_{model}"] = float(e.loc[6, "ratio"])
        summary[f"excess_ratio_L10_{model}"] = float(e.loc[10, "ratio"])

    # ---------- E2 diversity: observed vs N1 (same n per street)
    n, S, H = street_diversity(seq, cid, len(ch))
    dobs = diversity_by_bin(n, S, H).assign(model="observed")
    dn = []
    for r in range(min(a.reps, 20)):
        _, S0, H0 = street_diversity(shuffle_city(seq, cid, rng), cid, len(ch))
        dn.append(diversity_by_bin(n, S0, H0))
    dnull = pd.concat(dn).groupby("bin", sort=False).mean(numeric_only=True).reset_index().assign(model="shuffle_city")
    div = pd.concat([dobs, dnull])
    div.to_csv(os.path.join(out, "e2_diversity_by_n.csv"), index=False)
    m2 = n >= 2
    summary["spearman_n_H"] = float(pd.Series(n[m2]).corr(pd.Series(H[m2]), method="spearman"))
    with np.errstate(divide="ignore", invalid="ignore"):
        J = np.where(S >= 2, H / np.log(S), np.nan)
    m3 = S >= 2
    summary["spearman_n_pielou"] = float(pd.Series(n[m3]).corr(pd.Series(J[m3]), method="spearman"))
    per_street = pd.DataFrame({"street_id": ch["street_id"].values, "n_poi": n, "richness": S,
                               "shannon": H, "pielou": J,
                               "street_length_m": ch["street_length_m"].values})
    per_street.to_parquet(os.path.join(out, "e2_street_diversity.parquet"), index=False)

    # ---------- E3 bridging: observed vs nulls
    k_sample = None if len(vocab) <= 600 else 300
    G = adjacency_graph(seq, cid, vocab)
    bc, bcw, deg, stren = bridging_metrics(G, k_sample, a.seed)
    freq = np.bincount(seq, minlength=len(vocab))
    res = pd.DataFrame({"type": vocab, "freq": freq,
                        "degree": [deg[i] for i in range(len(vocab))],
                        "strength": [stren[i] for i in range(len(vocab))],
                        "betweenness": [bc[i] for i in range(len(vocab))],
                        "betweenness_w": [bcw[i] for i in range(len(vocab))]})
    for model, fn in (("shuffle_city", shuffle_city), ("shuffle_street", shuffle_street)):
        B, BW, D = [], [], []
        for r in range(a.reps_network):
            Gn = adjacency_graph(fn(seq, cid, rng), cid, vocab)
            b0, bw0, d0, _ = bridging_metrics(Gn, k_sample, a.seed + r + 1)
            B.append([b0[i] for i in range(len(vocab))])
            BW.append([bw0[i] for i in range(len(vocab))])
            D.append([d0[i] for i in range(len(vocab))])
        B, BW, D = map(np.array, (B, BW, D))
        for name, arr, col in (("betweenness", B, "betweenness"), ("betweenness_w", BW, "betweenness_w"),
                               ("degree", D, "degree")):
            mu, sd = arr.mean(0), arr.std(0, ddof=1)
            res[f"{name}_{model}_mean"] = mu
            with np.errstate(divide="ignore", invalid="ignore"):
                res[f"{name}_{model}_z"] = np.where(sd > 0, (res[col].values - mu) / sd, np.nan)
    res = res.sort_values("betweenness", ascending=False)
    res.to_csv(os.path.join(out, "e3_bridging_vs_null.csv"), index=False)
    summary["spearman_freq_betweenness"] = float(res["freq"].corr(res["betweenness"], method="spearman"))

    summary["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"{city}: done in {summary['seconds']} s | alpha_obs={summary['alpha_observed']:.2f} "
          f"N1={summary.get('alpha_shuffle_city_mean', np.nan):.2f} "
          f"N2={summary.get('alpha_shuffle_street_mean', np.nan):.2f} | "
          f"excess L6 N1={summary['excess_ratio_L6_shuffle_city']:.2f} "
          f"N2={summary['excess_ratio_L6_shuffle_street']:.2f}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cities", nargs="*")
    ap.add_argument("--chains", default="data/output/revision/chains")
    ap.add_argument("--config", default="main")
    ap.add_argument("--taxonomy", default="data/input/overture_categories.csv")
    ap.add_argument("--level", type=int, default=2)
    ap.add_argument("--out", default="data/output/revision/analysis")
    ap.add_argument("--reps", type=int, default=50, help="null replicates for pattern counts")
    ap.add_argument("--reps-network", dest="reps_network", type=int, default=20)
    ap.add_argument("--boot", type=int, default=100, help="street subsampling (80%, without replacement) replicates")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    hier = load_taxonomy(a.taxonomy)
    root = os.path.join(a.chains, a.config)
    cities = a.cities or sorted(os.listdir(root))
    rows = []
    for c in cities:
        try:
            rows.append(analyse_city(c, a, hier))
        except Exception as e:                       # keep going; report at the end
            print(f"FAILED {c}: {type(e).__name__}: {e}", flush=True)
    if rows:
        os.makedirs(os.path.join(a.out, a.config), exist_ok=True)
        pd.DataFrame(rows).to_csv(os.path.join(a.out, a.config, "summary_all_cities.csv"), index=False)


if __name__ == "__main__":
    main()
