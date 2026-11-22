"""
Step s13 - a grammar of the street.

Which functions sit next to each other, which keep apart, which mix freely, which form
blocks, and how long the blocks get. Sites as s04 (POIs within R m merged, labelled with
their most common level-2 category), at three levels: six letters (as s12: F food & drink,
S shopping, B business services, P personal services, C civic, O other), the level-1
domains and the level-2 categories.

Two layers for every unordered pair of labels {a, b} on neighbouring sites of a street:
  street layer  E2 / E1  do a and b share streets more than at random?   (aggregation)
  order layer   O / E2   on the streets they share, are they neighbours?  (sequence)
O is the observed number of neighbouring {a, b} pairs, E1 its exact expectation with the
labels shuffled across the city (N1), E2 with the labels shuffled within every street (N2,
each street's composition kept). log(O/E1) = log(E2/E1) + log(O/E2): the pull between two
labels splits exactly into aggregation and order.

Rules, per pair across cities (a pair counts in a city when E2 >= --min-E):
  together  O/E2 > 1 in a significant majority of cities (two-sided sign test, p < 0.01)
            and median O/E2 >= 1.05
  apart     O/E2 < 1 likewise and median O/E2 <= 1/1.05
  free      neither: no consistent preference once the street is given
and the same three classes on the street layer (share streets / separate streets /
indifferent).
Mixing (two different letters; s12 words against N3, which keeps every neighbouring pair):
when A and B meet, do they interleave (A-B-A-B) or hand over once (A-A-B-B)? Inserts: is
a single B between two A (A-B-A) more common than the pairs imply?
Blocks (a label with itself): run lengths against N3, which keeps the number of runs of
every label on every street and their mean length and leaves free only how the length is
split among the runs. A heavier tail than N3 = long blocks; a lighter one = a length limit.

Per city: <out>/R<R>/<city>/pairs_letters6.csv, pairs_l1.csv, pairs_l2.csv, runs_l2.csv
Aggregate: _grammar_letters6.csv, _grammar_l1.csv, _grammar_l2_pairs.csv,
           _grammar_l2_labels.csv, _mixing_letters6.csv, _inserts_letters6.csv,
           _blocks_letters6.csv, _report.txt

Usage  python code/s13_pair_rules.py --all [--time-limit 170]
       python code/s13_pair_rules.py --aggregate
"""
import argparse
import math
import os
import sys
import time
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seqlib as sq  # noqa: E402
from s12_beyond_pairs import L1_LETTER, LETTERS  # noqa: E402
from regions import REGION  # noqa: E402

MAXLEN = 8          # run lengths >= MAXLEN pooled
EFFECT = 1.05       # smallest median ratio that counts as a rule
P_RULE = 0.01       # sign test across cities


# ----------------------------------------------------------------------------- statistics
def pair_expect_N1(lab, cid, K):
    """Exact N1 expectation of sq.pair_counts (labels shuffled across the city)."""
    npairs = len(sq.adjacent(lab, cid)[0])
    cnt = np.bincount(lab, minlength=K).astype(float)
    N = cnt.sum()
    U = 2.0 * npairs * np.outer(cnt, cnt) / (N * (N - 1))
    U[np.diag_indices(K)] = npairs * cnt * (cnt - 1) / (N * (N - 1))
    return U


def pair_frame(lab, cid, cats, perms, K):
    """Observed, N1 and N2 neighbouring pairs of every unordered label pair (names sorted)."""
    O = sq.pair_counts(lab, cid, K).astype(float)
    E2 = sq.pair_expect_N2(lab, cid, K)
    E1 = pair_expect_N1(lab, cid, K)
    S1 = np.zeros((K, K))
    S2 = np.zeros((K, K))
    for p in perms:
        X = sq.pair_counts(lab[p], cid, K).astype(float)
        S1 += X
        S2 += X ** 2
    m = len(perms)
    V2 = np.maximum(S2 / m - (S1 / m) ** 2, 0) * m / max(m - 1, 1)
    iu = np.triu_indices(K)
    na, nb = cats[iu[0]].astype(str), cats[iu[1]].astype(str)
    swap = na > nb
    df = pd.DataFrame({"a": np.where(swap, nb, na), "b": np.where(swap, na, nb),
                       "O": O[iu], "E2": E2[iu], "E1": E1[iu], "V2": V2[iu]})
    return df[(df.E2 >= 1) | (df.O > 0)]


def run_table(lab, cid, K):
    """Runs of equal labels by label and length (lengths >= MAXLEN pooled), K x MAXLEN."""
    new = np.r_[True, (cid[1:] != cid[:-1]) | (lab[1:] != lab[:-1])]
    starts = np.flatnonzero(new)
    lens = np.diff(np.r_[starts, len(lab)])
    return np.bincount(lab[starts] * MAXLEN + np.minimum(lens, MAXLEN) - 1,
                       minlength=K * MAXLEN).astype(float).reshape(K, MAXLEN)


def sign_p(k, n):
    """Two-sided exact sign test: k of n cities above 1."""
    if n == 0:
        return np.nan
    m = max(k, n - k)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(m, n + 1)) / 2 ** n)


ORDER_RULES = ("together", "weakly together", "apart", "weakly apart", "free")
STREET_RULES = ("share streets", "weakly share", "separate streets", "weakly separate", "indifferent")


def rule(above, below, med, names):
    """Rule from the cities above and below 1 (ties left out) and the median ratio: a consistent
    direction (sign test) with a median beyond EFFECT, a consistent direction with a smaller
    median ('weakly'), or no consistent direction."""
    n = int(above + below)
    p = sign_p(int(above), n)
    if p >= P_RULE:
        return names[4]
    if above > below:
        return names[0] if med >= EFFECT else names[1]
    return names[2] if med <= 1 / EFFECT else names[3]


# ----------------------------------------------------------------------------- city
def analyse_city(city, a):
    out_dir = os.path.join(a.out, f"R{a.R:g}", city)
    if os.path.exists(os.path.join(out_dir, "runs_l2.csv")) and not a.overwrite:
        return
    t0 = time.time()
    rng = np.random.default_rng([a.seed, zlib.crc32(city.encode())])
    po = sq.load_pois(os.path.join(a.chains, a.config), city)
    _, S = sq.make_sites(po, a.R)
    cid = S.cid.values.astype(np.int64)
    n = len(S)
    perms = [np.lexsort((rng.random(n), cid)) for _ in range(a.reps)]
    letters = S.l1.map(L1_LETTER).fillna(5).astype(np.int64).values
    os.makedirs(out_dir, exist_ok=True)
    levels = (("letters6", letters, np.array(list(LETTERS))), ("l1",) + sq.codes(S.l1.values),
              ("l2",) + sq.codes(S.l2.values))
    for level, lab, cats in levels:
        pair_frame(lab, cid, cats, perms, len(cats)).assign(city=city).to_csv(
            os.path.join(out_dir, f"pairs_{level}.csv"), index=False)
    # level-2 run lengths: observed, N2, N3
    lab2, cats2 = sq.codes(S.l2.values)
    K2 = len(cats2)
    obs = run_table(lab2, cid, K2)
    n2 = np.mean([run_table(lab2[p], cid, K2) for p in perms[:a.reps_runs]], axis=0)
    sims = [run_table(sq.shuffle_doublet(lab2, cid, rng), cid, K2) for _ in range(a.reps_n3)]
    n3, v3 = np.mean(sims, axis=0), np.var(sims, axis=0, ddof=1)
    n_lab = np.bincount(lab2, minlength=K2)
    rows = []
    for k in np.flatnonzero(n_lab >= a.min_label_sites):
        for L in range(MAXLEN):
            rows.append({"city": city, "label": cats2[k], "sites": int(n_lab[k]), "length": L + 1,
                         "obs": obs[k, L], "N2": n2[k, L], "N3": n3[k, L], "N3_V": v3[k, L]})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "runs_l2.csv"), index=False)
    print(f"{city}: {n:,} sites, {K2} level-2 labels | {time.time() - t0:.0f} s", flush=True)


# ----------------------------------------------------------------------------- aggregate
def pair_rules(D, min_E, min_cities):
    """Across-city summary and rules for every pair (D: per-city pair rows)."""
    D = D[D.E2 >= min_E].copy()
    D["r_ord"] = D.O / D.E2
    D["r_str"] = D.E2 / D.E1
    # order ratio relative to all different-label neighbours of the city: like-with-like
    # attraction leaves fewer neighbours for different labels; is a pair above or below that?
    cr = D[D.a != D.b].groupby("city")[["O", "E2"]].sum()
    D["r_rel"] = D.r_ord / D.city.map(cr.O / cr.E2)
    D["z"] = (D.O - D.E2) / np.sqrt(D.V2.replace(0, np.nan))
    T = D.groupby(["a", "b"]).agg(cities=("city", "nunique"), O=("O", "sum"), E2=("E2", "sum"), E1=("E1", "sum"),
                                  med_ord=("r_ord", "median"), above_ord=("r_ord", lambda r: int((r > 1).sum())),
                                  below_ord=("r_ord", lambda r: int((r < 1).sum())),
                                  z_gt2=("z", lambda z: int((z > 2).sum())), z_lt2=("z", lambda z: int((z < -2).sum())),
                                  med_str=("r_str", "median"), above_str=("r_str", lambda r: int((r > 1).sum())),
                                  below_str=("r_str", lambda r: int((r < 1).sum())),
                                  med_rel=("r_rel", "median"), above_rel=("r_rel", lambda r: int((r > 1).sum())),
                                  below_rel=("r_rel", lambda r: int((r < 1).sum()))).reset_index()
    T = T[T.cities >= min_cities].copy()
    T["self"] = T.a == T.b
    T["pooled_ord"] = T.O / T.E2
    T["pooled_str"] = T.E2 / T.E1
    T["pooled_all"] = T.O / T.E1
    T["well_measured"] = (T.cities >= 20) & (T.E2 >= 200)
    T["p_ord"] = [sign_p(k, k + m) for k, m in zip(T.above_ord, T.below_ord)]
    T["p_str"] = [sign_p(k, k + m) for k, m in zip(T.above_str, T.below_str)]
    T["order_rule"] = [rule(k, b, m, ORDER_RULES) for k, b, m in zip(T.above_ord, T.below_ord, T.med_ord)]
    T["street_rule"] = [rule(k, b, m, STREET_RULES) for k, b, m in zip(T.above_str, T.below_str, T.med_str)]
    T["relative_rule"] = [rule(k, b, m, ORDER_RULES) if not s else ""
                          for k, b, m, s in zip(T.above_rel, T.below_rel, T.med_rel, T.self)]
    with np.errstate(divide="ignore", invalid="ignore"):
        la, lo = np.log(T.pooled_all), np.log(T.pooled_ord)
        T["order_share"] = np.where(np.abs(la) > 0.05, lo / la, np.nan)  # share of log(O/E1) that is order
    return T


def load(root, cities, name):
    fs = [os.path.join(root, c, name) for c in cities if os.path.exists(os.path.join(root, c, name))]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else None


def word_lookup(W, word):
    """Rows of one word in either reading direction (s12 keeps one canonical direction)."""
    rev = "-".join(reversed(word.split("-")))
    return W[W.word.isin({word, rev})]


def mixing(phr_root, min_N3=5):
    """Interleaving vs a single hand-over, and inserts, for every pair of letters (s12 words)."""
    cities = sorted(c for c in os.listdir(phr_root) if os.path.exists(os.path.join(phr_root, c, "words.csv")))
    W = pd.concat([pd.read_csv(os.path.join(phr_root, c, "words.csv")) for c in cities], ignore_index=True)
    mix, ins = [], []
    for i, A in enumerate(LETTERS):
        for B in LETTERS[i + 1:]:
            parts = {}
            for name, words in (("alternate", [f"{A}-{B}-{A}-{B}"]), ("switch", [f"{A}-{A}-{B}-{B}"]),
                                ("sandwich", [f"{A}-{B}-{B}-{A}", f"{B}-{A}-{A}-{B}"])):
                d = pd.concat([word_lookup(W, w) for w in words]).groupby("city")[["obs", "N3", "N3_V"]].sum()
                parts[name] = d
            j = parts["alternate"].join(parts["switch"], lsuffix="_alt", rsuffix="_sw", how="inner")
            j = j[(j.N3_alt >= min_N3) & (j.N3_sw >= min_N3)]
            r_alt, r_sw = j.obs_alt / j.N3_alt, j.obs_sw / j.N3_sw
            ix = np.log2(np.maximum(r_alt, 1e-9) / np.maximum(r_sw, 1e-9))
            above, below = int((ix > 0).sum()), int((ix < 0).sum())
            p = sign_p(above, above + below)
            mix.append({"a": A, "b": B, "cities": len(j), "alternate_obs": j.obs_alt.sum(),
                        "alternate_vs_N3": j.obs_alt.sum() / j.N3_alt.sum(), "switch_obs": j.obs_sw.sum(),
                        "switch_vs_N3": j.obs_sw.sum() / j.N3_sw.sum(), "median_interleave_log2": ix.median(),
                        "interleave_above": above, "interleave_below": below, "p": p,
                        "mode": ("interleave" if p < P_RULE and above > below else
                                 "hand over" if p < P_RULE else "either")})
    for host in LETTERS:
        for x in LETTERS:
            if x == host:
                continue
            d = word_lookup(W, f"{host}-{x}-{host}").groupby("city")[["obs", "N3", "N3_V"]].sum()
            d = d[d.N3 >= min_N3]
            r = d.obs / d.N3
            above, below = int((r > 1).sum()), int((r < 1).sum())
            ins.append({"host": host, "insert": x, "cities": len(d), "obs": d.obs.sum(),
                        "vs_N3": d.obs.sum() / max(d.N3.sum(), 1e-9), "median_vs_N3": r.median(),
                        "above": above, "below": below, "p": sign_p(above, above + below),
                        "z_gt2": int(((d.obs - d.N3) / np.sqrt(d.N3_V.replace(0, np.nan)) > 2).sum())})
    return pd.DataFrame(mix), pd.DataFrame(ins)


def tails(R, key, min_N3=5, lengths=(2, 3, 4, 5, 6)):
    """Run lengths >= L, observed / N3, per key (letter or label) across cities."""
    rows = []
    for (c, k), d in R.groupby(["city", key]):
        d = d.sort_values("length")
        o = d.obs.values[::-1].cumsum()[::-1]
        e3 = d.N3.values[::-1].cumsum()[::-1]
        e2 = d.N2.values[::-1].cumsum()[::-1]
        for L in lengths:
            if L <= len(o):
                rows.append({"city": c, key: k, "L": L, "obs_ge": o[L - 1], "N3_ge": e3[L - 1], "N2_ge": e2[L - 1]})
    T = pd.DataFrame(rows)
    T = T[T.N3_ge >= min_N3]
    T["r"] = T.obs_ge / T.N3_ge
    T["above"] = T.r > 1 + 1e-9
    T["below"] = T.r < 1 - 1e-9                       # ties: N3 could not change the runs
    out = T.groupby([key, "L"]).agg(cities=("city", "nunique"), obs_ge=("obs_ge", "sum"), N3_ge=("N3_ge", "sum"),
                                    N2_ge=("N2_ge", "sum"), median_vs_N3=("r", "median"),
                                    above=("above", "sum"), below=("below", "sum")).reset_index()
    out["vs_N3"] = out.obs_ge / out.N3_ge
    out["vs_N2"] = out.obs_ge / out.N2_ge
    out["p"] = [sign_p(int(k), int(k + m)) for k, m in zip(out.above, out.below)]
    return out


def combined_tail(R, key, L):
    """All letters or labels of a city pooled: runs >= L observed / N3; sign test across cities."""
    d = R[R.length >= L].groupby("city")[["obs", "N3"]].sum()
    d = d[d.N3 >= 5]
    r = d.obs / d.N3
    above, below = int((r > 1 + 1e-9).sum()), int((r < 1 - 1e-9).sum())
    return (f"L>={L} {d.obs.sum() / d.N3.sum():.3f}, median {r.median():.3f} ({above}:{below}, "
            f"p {sign_p(above, above + below):.2g})")


def block_rule(t, key):
    """Long blocks / length limit / none, from the tail at L >= 4 (fallback L >= 3) against N3."""
    rows = []
    for k, d in t.groupby(key):
        d = d.set_index("L")
        L = 4 if 4 in d.index and d.loc[4, "cities"] >= 10 else 3
        if L not in d.index:
            continue
        r = d.loc[L]
        cls = ("long blocks" if r.p < P_RULE and r.above > r.below else
               "length limit" if r.p < P_RULE and r.above < r.below else "no tail difference")
        rows.append({key: k, "tail_L": L, "tail_cities": int(r.cities), "tail_vs_N3": r.vs_N3,
                     "tail_above": int(r.above), "tail_below": int(r.below), "tail_p": r.p, "block_rule": cls})
    return pd.DataFrame(rows)


def aggregate(a):
    root = os.path.join(a.out, f"R{a.R:g}")
    cities = sorted(c for c in os.listdir(root) if os.path.exists(os.path.join(root, c, "runs_l2.csv")))
    lines = [f"{len(cities)} cities, sites R = {a.R:g} m. Order layer O/E2 (on shared streets, are they neighbours?),"
             f" street layer E2/E1 (do they share streets?). Rules: sign test across cities p < {P_RULE} and median"
             f" ratio beyond {EFFECT} (or 1/{EFFECT})."]
    tabs = {}
    for level, min_c in (("letters6", a.min_cities), ("l1", a.min_cities), ("l2", a.min_cities_l2)):
        D = load(root, cities, f"pairs_{level}.csv")
        T = pair_rules(D, a.min_E, min_c)
        T.to_csv(os.path.join(root, "_grammar_l2_pairs.csv" if level == "l2" else f"_grammar_{level}.csv"),
                 index=False)
        tabs[level] = T
        cross, self_ = T[~T.self], T[T.self]
        if level == "l2":
            cross = cross[cross.well_measured]
        lines.append(f"\n[{level}] pairs in >= {min_c} cities: {len(cross)} different-label"
                     f"{' (>= 20 cities and >= 200 expected pairs)' if level == 'l2' else ''}, {len(self_)} same-label")
        for nm, d in (("different labels", cross), ("same label", self_)):
            oc = d.order_rule.value_counts()
            sc = d.street_rule.value_counts()
            lines.append(f"  {nm}: order layer " + ", ".join(f"{k} {oc.get(k, 0)}" for k in ORDER_RULES)
                         + " | street layer " + ", ".join(f"{k} {sc.get(k, 0)}" for k in STREET_RULES))
        rc = cross.relative_rule.value_counts()
        lines.append("  different labels, order relative to all different-label neighbours: " +
                     ", ".join(f"{k} {rc.get(k, 0)}" for k in ORDER_RULES))
        ct = pd.crosstab(cross.street_rule, cross.order_rule).reindex(
            index=[k for k in STREET_RULES if k in set(cross.street_rule)],
            columns=[k for k in ORDER_RULES if k in set(cross.order_rule)])
        lines.append("  different labels, street layer (rows) x order layer (columns):")
        lines += ["    " + s for s in ct.to_string().split("\n")]
        if len(self_):
            lines.append(f"  same label: median pooled order ratio {self_.pooled_ord.median():.2f}, street ratio "
                         f"{self_.pooled_str.median():.2f}; share of log(O/E1) that is order: median "
                         f"{self_.order_share.median():.2f}")
        if level != "l2":
            lines.append("  pairs (pooled O/E2 | median | cities above:below 1 | median relative to different-label"
                         " neighbours | street E2/E1 median | rules: order; relative; street):")
            for _, r in T.sort_values("pooled_ord", ascending=False).iterrows():
                lines.append(f"    {r.a} - {r.b}: {r.pooled_ord:.3f} | {r.med_ord:.3f} | {r.above_ord}:{r.below_ord} | "
                             f"{r.med_rel:.3f} | {r.med_str:.2f} | {r.order_rule}; {r.relative_rule or '-'}; "
                             f"{r.street_rule}")
        else:
            tog = cross.order_rule.isin(ORDER_RULES[:2])
            apa = cross.order_rule.isin(ORDER_RULES[2:4])
            for title, d in (("together (different labels), by median O/E2", cross[cross.order_rule == "together"]
                              .sort_values("med_ord", ascending=False).head(20)),
                             ("apart (different labels), by median O/E2", cross[cross.order_rule == "apart"]
                              .sort_values("med_ord").head(20)),
                             ("share streets but (weakly) apart on them",
                              cross[apa & cross.street_rule.isin(STREET_RULES[:2])].sort_values("med_ord").head(10)),
                             ("separate streets but (weakly) together where they meet",
                              cross[tog & cross.street_rule.isin(STREET_RULES[2:4])]
                              .sort_values("med_ord", ascending=False).head(10))):
                lines.append(f"  {title}: {len(d)} shown")
                for _, r in d.iterrows():
                    lines.append(f"    {r.a} - {r.b}: O/E2 {r.med_ord:.2f} ({r.above_ord}/{r.cities}), E2/E1 "
                                 f"{r.med_str:.2f}")
    # mixing and inserts (letters, from s12)
    mix, ins = mixing(os.path.join(a.phrases, f"R{a.R:g}"))
    mix.to_csv(os.path.join(root, "_mixing_letters6.csv"), index=False)
    ins.to_csv(os.path.join(root, "_inserts_letters6.csv"), index=False)
    mc = mix["mode"].value_counts()
    lines.append(f"\nmixing of two different letters (s12 words vs N3): interleave {mc.get('interleave', 0)}, hand over "
                 f"{mc.get('hand over', 0)}, either {mc.get('either', 0)} of {len(mix)} pairs; pooled A-B-A-B vs N3 "
                 f"median {mix.alternate_vs_N3.median():.3f}, A-A-B-B vs N3 median {mix.switch_vs_N3.median():.3f}")
    for _, r in mix.sort_values("median_interleave_log2", ascending=False).iterrows():
        lines.append(f"    {r.a}{r.b}: ABAB/N3 {r.alternate_vs_N3:.3f}, AABB/N3 {r.switch_vs_N3:.3f}, interleave "
                     f"log2 {r.median_interleave_log2:+.3f} ({r.interleave_above}/{r.cities}) -> {r['mode']}")
    lines.append("  inserts host-x-host, observed / N3 (cities above 1):")
    piv = ins.pivot(index="host", columns="insert", values="vs_N3").reindex(index=list(LETTERS), columns=list(LETTERS))
    lines += ["    " + s for s in piv.round(3).to_string().split("\n")]
    # blocks: letters (s12 runs) and level-2 labels (here)
    RL = load(os.path.join(a.phrases, f"R{a.R:g}"),
              sorted(os.listdir(os.path.join(a.phrases, f"R{a.R:g}"))), "runs.csv")
    tl = tails(RL, "letter")
    bl = block_rule(tl, "letter")
    tl.to_csv(os.path.join(root, "_blocks_letters6.csv"), index=False)
    lines.append("\nblocks, all letters together: runs >= L, observed / N3 per city (cities above : below 1)")
    lines.append("  " + " | ".join(combined_tail(RL, "letter", L) for L in (2, 3, 4, 5, 6)))
    lines.append("\nblocks, letters: runs of length >= L, observed / N3 (cities above 1 : below 1)")
    for letter in LETTERS:
        d = tl[tl.letter == letter].set_index("L")
        cells = [f"L>={L} {d.loc[L, 'vs_N3']:.3f} ({int(d.loc[L, 'above'])}:{int(d.loc[L, 'below'])})"
                 for L in d.index]
        b = bl[bl.letter == letter]
        lines.append(f"  {letter}: " + " | ".join(cells) + (f" -> {b.block_rule.iloc[0]}" if len(b) else ""))
    R2 = load(root, cities, "runs_l2.csv")
    lines.append("\nblocks, all level-2 labels together: runs >= L, observed / N3 per city (cities above : below 1)")
    lines.append("  " + " | ".join(combined_tail(R2, "label", L) for L in (2, 3, 4, 5)))
    t2 = tails(R2, "label")
    b2 = block_rule(t2, "label")
    L2 = tabs["l2"]
    sl = L2[L2.self].rename(columns={"a": "label"})[["label", "cities", "pooled_ord", "med_ord", "above_ord",
                                                      "pooled_str", "med_str", "order_rule", "street_rule",
                                                      "order_share"]]
    sl = sl.merge(b2, on="label", how="left")
    for L in (2, 3, 5):
        x = t2[t2.L == L].set_index("label")
        sl[f"runs_ge{L}_vs_N3"] = sl.label.map(x.vs_N3)
        sl[f"runs_ge{L}_vs_N2"] = sl.label.map(x.vs_N2)
    th = os.path.join(a.themes, f"R{a.R:g}", "_themes_l2.csv")
    if os.path.exists(th):
        TH = pd.read_csv(th)
        TH = TH[TH.null == "N2"]
        for sig in ("runs", "one_block"):
            x = TH[TH.signature == sig].set_index("lab")
            sl[f"theme_{sig}_vs_N2"] = sl.label.map(x.pooled_ratio)
            sl[f"theme_{sig}_cities"] = sl.label.map(x.cities)
    sl.to_csv(os.path.join(root, "_grammar_l2_labels.csv"), index=False)
    bc = sl.block_rule.value_counts()
    lines.append(f"\nblocks, level-2 labels with a same-label pair in >= {a.min_cities_l2} cities ({len(sl)}): order rule "
                 f"together {int((sl.order_rule == 'together').sum())}; tail vs N3: " +
                 ", ".join(f"{k} {bc.get(k, 0)}" for k in ("long blocks", "length limit", "no tail difference")))
    lines.append("  label: O/E2 (cities above) | E2/E1 | order share of log(O/E1) | runs>=2 vs N2 | tail vs N3 -> rule")
    for _, r in sl.sort_values("med_ord", ascending=False).iterrows():
        tail = (f"L>={int(r.tail_L)} {r.tail_vs_N3:.2f} ({int(r.tail_above)}:{int(r.tail_below)}) -> {r.block_rule}"
                if pd.notna(r.get("tail_L")) else "-")
        lines.append(f"    {r.label}: {r.med_ord:.2f} ({r.above_ord}/{r.cities}) | {r.med_str:.2f} | "
                     f"{r.order_share:.2f} | {r.runs_ge2_vs_N2:.2f} | {tail}")
    rep = "\n".join(lines)
    open(os.path.join(root, "_report.txt"), "w", encoding="utf-8").write(rep)
    print(rep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cities", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--chains", default="data/output/revision/chains")
    ap.add_argument("--config", default="main")
    ap.add_argument("--out", default="data/output/revision/grammar")
    ap.add_argument("--phrases", default="data/output/revision/phrases", help="s12 output (words, runs)")
    ap.add_argument("--themes", default="data/output/revision/street_types", help="s09 output (themes)")
    ap.add_argument("--R", type=float, default=3.0)
    ap.add_argument("--reps", type=int, default=20, help="N2 shuffles for the variance of pair counts")
    ap.add_argument("--reps-runs", dest="reps_runs", type=int, default=10, help="N2 shuffles for run lengths")
    ap.add_argument("--reps-n3", dest="reps_n3", type=int, default=6, help="N3 shuffles, level-2 run lengths")
    ap.add_argument("--min-label-sites", dest="min_label_sites", type=int, default=20)
    ap.add_argument("--min-E", dest="min_E", type=float, default=5.0)
    ap.add_argument("--min-cities", dest="min_cities", type=int, default=20)
    ap.add_argument("--min-cities-l2", dest="min_cities_l2", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--time-limit", dest="time_limit", type=float, default=None)
    a = ap.parse_args()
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
