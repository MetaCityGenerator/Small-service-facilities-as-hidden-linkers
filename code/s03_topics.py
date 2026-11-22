"""
Step s03 - LDA topics, cross-topic presence (CTP) and topic diversity of
street chains, with controls for chain length and category frequency.

Addresses
  R1-9   topic entropy rising with chain length may be mechanical -> compare with
         the entropy expected for the same number of randomly drawn POIs
  R1-10, R1-15, R1-16  documents the LDA set-up explicitly (saved in lda_info.json)
  R3     'catalyst' -> is a high CTP more than an effect of how common a category is?

Set-up (same as v1 unless noted)
  document  = one street chain (all chains with >= 1 POI), tokens = level-2 categories
  LDA       = gensim LdaModel, k = 6, passes = 20, random_state = 42, symmetric priors
  CTP(t)    = sum_{i<j} min(phi_i(t), phi_j(t)),   phi_k(t) = P(t | topic k)
  token topic label = argmax_k P(k | t) with P(k|t) ∝ phi_k(t) * P(k)

Outputs  <out>/<config>/<city>/
  lda_info.json            vocabulary size, coherence (c_v), perplexity, priors
  topic_terms.csv          top 30 terms per topic
  ctp.csv                  per category: freq, CTP, CTP residual given log-frequency,
                           ranks
  topic_entropy_by_n.csv   mean topic entropy by chain length, observed vs
                           shuffled (N1) chains with identical lengths
  topic_k_sensitivity.csv  (optional, --k-range) coherence/perplexity + CTP rank
                           correlation with k=6

Usage
  python code/s03_topics.py --chains data/output/revision/chains --config main \
         --taxonomy data/input/overture_categories.csv london amsterdam
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
import warnings

import numpy as np
import pandas as pd
from gensim.corpora import Dictionary
from gensim.models import CoherenceModel, LdaModel

import s02_original_analyses as R

warnings.filterwarnings("ignore")
logging.getLogger("gensim").setLevel(logging.ERROR)

N_BINS = R.N_BINS


def train_lda(texts, k, seed=42, passes=20):
    dic = Dictionary(texts)
    corpus = [dic.doc2bow(t) for t in texts]
    lda = LdaModel(corpus=corpus, id2word=dic, num_topics=k, passes=passes,
                   random_state=seed)
    return dic, corpus, lda


def ctp_scores(lda):
    phi = lda.get_topics()                    # k x V, rows sum to 1
    k = phi.shape[0]
    ctp = np.zeros(phi.shape[1])
    for i in range(k - 1):
        for j in range(i + 1, k):
            ctp += np.minimum(phi[i], phi[j])
    return phi, ctp


def token_topic_labels(lda, corpus):
    phi = lda.get_topics()
    # corpus-level topic weights P(k)
    gamma, _ = lda.inference(corpus)
    pk = gamma.sum(0) / gamma.sum()
    post = phi * pk[:, None]
    return post.argmax(0)                     # topic label per vocabulary id


def chain_topic_entropy(labels_per_token, cid, nchains, k):
    df = pd.DataFrame({"c": cid, "z": labels_per_token})
    cnt = df.groupby(["c", "z"]).size().rename("m").reset_index()
    n = np.bincount(cid, minlength=nchains)
    p = cnt["m"].values / n[cnt["c"].values]
    H = np.bincount(cnt["c"], weights=-p * np.log(p), minlength=nchains)
    T = np.bincount(cnt["c"], minlength=nchains)          # number of distinct topics
    return n, H, T


def entropy_by_bin(n, H, T, k):
    rows = []
    for lo, hi in N_BINS:
        m = (n >= lo) & (n <= hi)
        hmax = np.log(np.minimum(n[m], k)) if m.any() else np.array([np.nan])
        with np.errstate(divide="ignore", invalid="ignore"):
            hn = np.where(hmax > 0, H[m] / hmax, np.nan)
        rows.append(dict(bin=f"{lo}-{hi}" if hi < 10 ** 9 else f">={lo}", n_streets=int(m.sum()),
                         topic_entropy=float(np.mean(H[m])) if m.any() else np.nan,
                         topic_entropy_norm=float(np.nanmean(hn)) if m.any() else np.nan,
                         n_topics=float(np.mean(T[m])) if m.any() else np.nan))
    return pd.DataFrame(rows)


def analyse_city(city, a, hier):
    t0 = time.time()
    out = os.path.join(a.out, a.config, city)
    os.makedirs(out, exist_ok=True)
    ch, seg, seq, cid, lens, vocab = R.load_chains(a.chains, a.config, city, hier, a.level)
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    texts = [list(vocab[seq[s:s + l]]) for s, l in zip(starts, lens)]
    dic, corpus, lda = train_lda(texts, a.k, a.seed)
    coh = CoherenceModel(model=lda, texts=texts, dictionary=dic, coherence="c_v",
                         processes=1).get_coherence()
    info = dict(city=city, config=a.config, level=a.level, k=a.k, passes=20, seed=a.seed,
                n_documents=len(texts), vocabulary=len(dic), n_tokens=int(len(seq)),
                coherence_cv=float(coh), log_perplexity=float(lda.log_perplexity(corpus)),
                alpha="symmetric 1/k (gensim default)", eta="symmetric 1/k (gensim default)",
                document="one street segment chain, bag of level-2 categories")
    # top terms
    rows = []
    for z in range(a.k):
        for rank, (term, p) in enumerate(lda.show_topic(z, topn=30), 1):
            rows.append(dict(topic=z + 1, rank=rank, term=term, prob=p))
    pd.DataFrame(rows).to_csv(os.path.join(out, "topic_terms.csv"), index=False)

    # ---- CTP and frequency control
    phi, ctp = ctp_scores(lda)
    terms = [dic[i] for i in range(len(dic))]
    freq = np.array([dic.cfs[i] for i in range(len(dic))], float)
    df = pd.DataFrame({"type": terms, "freq": freq, "ctp": ctp})
    x = np.log(df["freq"].values)
    y = np.log(df["ctp"].values + 1e-12)
    A = np.vstack([np.ones_like(x), x]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    df["log_ctp_resid"] = y - A @ coef
    df["rank_ctp"] = df["ctp"].rank(ascending=False)
    df["rank_freq"] = df["freq"].rank(ascending=False)
    df["rank_resid"] = df["log_ctp_resid"].rank(ascending=False)
    df = df.sort_values("ctp", ascending=False)
    df.to_csv(os.path.join(out, "ctp.csv"), index=False)
    info["spearman_ctp_freq"] = float(df["ctp"].corr(df["freq"], method="spearman"))
    info["loglog_slope_ctp_on_freq"] = float(coef[1])
    big = df[df["freq"] >= 20]
    info["spearman_ctp_freq_types_freq_ge20"] = float(big["ctp"].corr(big["freq"], method="spearman"))

    # ---- topic entropy by chain length: observed vs shuffled chains of same length
    lab_vocab = token_topic_labels(lda, corpus)
    tok_ids = np.array([dic.token2id[v] for v in vocab])          # vocab code -> dic id
    lab = lab_vocab[tok_ids[seq]]
    n, H, T = chain_topic_entropy(lab, cid, len(ch), a.k)
    obs = entropy_by_bin(n, H, T, a.k).assign(model="observed")
    rng = np.random.default_rng(a.seed)
    nulls = []
    for r in range(a.reps):
        lab0 = lab_vocab[tok_ids[R.shuffle_city(seq, cid, rng)]]
        _, H0, T0 = chain_topic_entropy(lab0, cid, len(ch), a.k)
        nulls.append(entropy_by_bin(n, H0, T0, a.k))
    nul = pd.concat(nulls).groupby("bin", sort=False).mean(numeric_only=True).reset_index() \
            .assign(model="shuffle_city")
    pd.concat([obs, nul]).to_csv(os.path.join(out, "topic_entropy_by_n.csv"), index=False)

    # ---- optional: seed stability of CTP (LDA solutions differ between random starts)
    if a.seeds:
        seeds = [int(v) for v in a.seeds.split(",")]
        cols = {}
        for sd_ in seeds:
            d2, c2, l2 = train_lda(texts, a.k, sd_)
            _, ctp2 = ctp_scores(l2)
            cols[f"seed_{sd_}"] = pd.Series(ctp2, index=[d2[i] for i in range(len(d2))])
        S = pd.DataFrame(cols)
        S["ctp_ensemble_mean"] = S.mean(1)
        S["ctp_ensemble_sd"] = S[[c for c in S if c.startswith("seed_")]].std(1)
        S.sort_values("ctp_ensemble_mean", ascending=False).to_csv(os.path.join(out, "ctp_seed_stability.csv"))
        sc = S[[c for c in S if c.startswith("seed_")]]
        rho = sc.corr(method="spearman").values
        iu = np.triu_indices(len(seeds), 1)
        tops = [set(sc[c].nlargest(10).index) for c in sc]
        info["ctp_seed_mean_spearman"] = float(rho[iu].mean())
        info["ctp_seed_mean_top10_overlap"] = float(np.mean([len(tops[i] & tops[j]) for i, j in zip(*iu)]))

    # ---- optional: k sensitivity
    if a.k_range:
        ks = [int(v) for v in a.k_range.split(",")]
        rows = []
        for k in ks:
            d2, c2, l2 = train_lda(texts, k, a.seed)
            cv = CoherenceModel(model=l2, texts=texts, dictionary=d2, coherence="c_v",
                                processes=1).get_coherence()
            _, ctp2 = ctp_scores(l2)
            s2 = pd.Series(ctp2, index=[d2[i] for i in range(len(d2))])
            common = df.set_index("type")["ctp"]
            rho = common.corr(s2.reindex(common.index), method="spearman")
            rows.append(dict(k=k, coherence_cv=cv, log_perplexity=l2.log_perplexity(c2),
                             spearman_ctp_vs_k6=rho))
        pd.DataFrame(rows).to_csv(os.path.join(out, "topic_k_sensitivity.csv"), index=False)

    info["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "lda_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    top = ", ".join(df["type"].head(6))
    print(f"{city}: c_v={coh:.3f} rho(CTP,freq)={info['spearman_ctp_freq']:.2f} "
          f"seed-rho={info.get('ctp_seed_mean_spearman', float('nan')):.2f} | top CTP: {top} "
          f"| {info['seconds']} s")
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cities", nargs="*")
    ap.add_argument("--chains", default="data/output/revision/chains")
    ap.add_argument("--config", default="main")
    ap.add_argument("--taxonomy", default="data/input/overture_categories.csv")
    ap.add_argument("--level", type=int, default=2)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--k-range", dest="k_range", default="", help="e.g. 2,3,4,5,6,7,8,9")
    ap.add_argument("--seeds", default="", help="e.g. 1,2,3,4,5 for CTP seed stability")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/output/revision/analysis")
    a = ap.parse_args()
    hier = R.load_taxonomy(a.taxonomy)
    root = os.path.join(a.chains, a.config)
    cities = a.cities or sorted(os.listdir(root))
    rows = []
    for c in cities:
        try:
            rows.append(analyse_city(c, a, hier))
        except Exception as e:                       # keep going; report at the end
            print(f"FAILED {c}: {type(e).__name__}: {e}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, a.config, "lda_summary_all_cities.csv"), index=False)


if __name__ == "__main__":
    main()
