"""
Step s12 - "phrases": is there order beyond neighbouring pairs?

Alphabet. Sites (POIs within R m merged, as s04) are written with six letters:
  F food & drink, S shopping, B business and professional services, P personal and
  lifestyle services, C civic (health care, education, community and government,
  culture and religion), O other (leisure, sport, lodging, transport and vehicles).
The level-1 domains (13 letters) are used for J2 as well.

Statistics of one arrangement (streets have no direction, so a word and its reverse are
the same word):
  J2     I(X_{i-2}; X_i | X_{i-1}), conditional mutual information of three consecutive
         sites, symmetrised: what the site two steps back adds once the middle is known
  words  counts of every 3- and 4-site word (consecutive sites on one street)
  runs   run lengths per letter (a run = consecutive sites with the same letter)
Null models:
  N2   letters shuffled within each street (composition kept)
  N2e  as N2 with the first and last site of every street kept (for J2, same ends as N3)
  N3   every street's directed neighbouring pairs and its first and last site kept
       (random Eulerian path, seqlib.shuffle_doublet). With pairs fixed, the number of
       runs of each letter and their mean length are fixed too; what N3 leaves free is how
       the pairs chain into words and how the run lengths are spread.
Order beyond pairs = observed - N3. A word enriched against N3 in many cities is a
"phrase"; a run-length distribution narrower than N3 is a length limit, a wider one long
blocks.

Per city: <out>/R<R>/<city>/{j2.csv, words.csv, runs.csv}. Aggregate: _j2.csv, _words.csv,
_runs.csv, _report.txt.

Usage  python code/s12_beyond_pairs.py --all [--time-limit 170]
       python code/s12_beyond_pairs.py --aggregate
"""
import argparse
import os
import sys
import time
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seqlib as sq  # noqa: E402
from regions import REGION  # noqa: E402

LETTERS = "FSBPCO"
LETTER_NAME = {"F": "food & drink", "S": "shopping", "B": "business services", "P": "personal services",
               "C": "civic (health, education, community, culture)", "O": "other (leisure, lodging, transport)"}
L1_LETTER = {"food_and_drink": 0, "eat_and_drink": 0, "shopping": 1, "retail": 1,
             "services_and_business": 2, "professional_services": 2, "financial_service": 2,
             "real_estate": 2, "business_to_business": 2, "private_establishments_and_corporates": 2,
             "home_service": 2, "lifestyle_services": 3, "beauty_and_spa": 3, "pets": 3,
             "health_care": 4, "health_and_medical": 4, "education": 4, "community_and_government": 4,
             "public_service_and_government": 4, "cultural_and_historic": 4, "religious_organization": 4}
MAXLEN = 8          # run lengths >= MAXLEN are pooled


# ----------------------------------------------------------------------------- statistics
def triplets(cid):
    return np.flatnonzero((cid[:-2] == cid[1:-1]) & (cid[1:-1] == cid[2:]))


def j2(lab, i, K):
    code_f = (lab[i] * K + lab[i + 1]) * K + lab[i + 2]
    code_r = (lab[i + 2] * K + lab[i + 1]) * K + lab[i]
    P = (np.bincount(code_f, minlength=K ** 3) + np.bincount(code_r, minlength=K ** 3)).astype(float)
    P = P.reshape(K, K, K) / P.sum()
    pab, pbc, pb = P.sum(2), P.sum(0), P.sum((0, 2))
    a, b, c = np.nonzero(P)
    p = P[a, b, c]
    return float((p * np.log2(p * pb[b] / (pab[a, b] * pbc[b, c]))).sum())


def word_counts(lab, cid, k, A):
    """Counts of every word of k consecutive sites, a word and its reverse pooled."""
    m = len(lab) - k + 1
    idx = np.flatnonzero(cid[:m] == cid[k - 1:])
    fwd = np.zeros(len(idx), np.int64)
    rev = np.zeros(len(idx), np.int64)
    for j in range(k):
        fwd = fwd * A + lab[idx + j]
        rev = rev * A + lab[idx + k - 1 - j]
    return np.bincount(np.minimum(fwd, rev), minlength=A ** k).astype(float)


def run_counts(lab, cid, A):
    new = np.r_[True, (cid[1:] != cid[:-1]) | (lab[1:] != lab[:-1])]
    starts = np.flatnonzero(new)
    lens = np.diff(np.r_[starts, len(lab)])
    return np.bincount(lab[starts] * MAXLEN + np.minimum(lens, MAXLEN) - 1,
                       minlength=A * MAXLEN).astype(float).reshape(A, MAXLEN)


def shuffle_fixed_ends(lab, cid, rng):
    first = np.r_[True, cid[1:] != cid[:-1]]
    last = np.r_[cid[:-1] != cid[1:], True]
    inner = np.flatnonzero(~first & ~last)
    out = lab.copy()
    order = np.lexsort((rng.random(len(inner)), cid[inner]))
    out[inner] = lab[inner[order]]
    return out


def word_name(code, k, A):
    s = []
    for _ in range(k):
        code, r = divmod(code, A)
        s.append(LETTERS[r])
    return "-".join(reversed(s))


def canonical_codes(k, A):
    """Codes that are the canonical (smaller) member of a word / reverse pair."""
    out = []
    for code in range(A ** k):
        digits, c = [], code
        for _ in range(k):
            c, r = divmod(c, A)
            digits.append(r)
        rev = 0
        for d in digits:
            rev = rev * A + d
        if code <= rev:
            out.append(code)
    return np.array(out)


# ----------------------------------------------------------------------------- city
def analyse_city(city, a):
    out_dir = os.path.join(a.out, f"R{a.R:g}", city)
    if os.path.exists(os.path.join(out_dir, "runs.csv")) and not a.overwrite:
        return
    t0 = time.time()
    rng = np.random.default_rng([a.seed, zlib.crc32(city.encode())])
    po = sq.load_pois(os.path.join(a.chains, a.config), city)
    _, S = sq.make_sites(po, a.R)
    cid = S.cid.values.astype(np.int64)
    i3 = triplets(cid)
    n_s = np.bincount(cid)
    st4 = n_s >= 4
    A = len(LETTERS)
    coarse = S.l1.map(L1_LETTER).fillna(5).astype(np.int64).values
    l1, l1_cats = sq.codes(S.l1.values)
    j2_rows, words, runs = [], {}, {}
    for level, lab, K in (("letters6", coarse, A), ("l1", l1, len(l1_cats))):
        reps_n3 = a.reps_n3 if level == "letters6" else a.reps_n3_l1
        row = {"city": city, "level": level, "K": K, "triplets": len(i3), "J2_obs": j2(lab, i3, K)}
        if level == "letters6":
            words["obs"] = {k: word_counts(lab, cid, k, A) for k in (3, 4)}
            runs["obs"] = run_counts(lab, cid, A)
        for name, fn, reps in (("N2", lambda x: sq.shuffle_street(x, cid, rng), a.reps),
                               ("N2e", lambda x: shuffle_fixed_ends(x, cid, rng), a.reps),
                               ("N3", lambda x: sq.shuffle_doublet(x, cid, rng), reps_n3)):
            vals, wk, rn = [], {3: [], 4: []}, []
            changed = np.zeros(len(n_s), bool)
            for _ in range(reps):
                s = fn(lab)
                vals.append(j2(s, i3, K))
                if level == "letters6" and name in ("N2", "N3"):
                    for k in (3, 4):
                        wk[k].append(word_counts(s, cid, k, A))
                    rn.append(run_counts(s, cid, A))
                if name == "N3":
                    changed |= np.bincount(cid, weights=(s != lab).astype(float), minlength=len(n_s)) > 0
            row[f"J2_{name}"] = float(np.mean(vals))
            row[f"J2_{name}_sd"] = float(np.std(vals, ddof=1)) if reps > 1 else np.nan
            if name == "N3":
                row["N3_variable_streets"] = float(changed[st4].mean()) if st4.any() else np.nan
            if level == "letters6" and name in ("N2", "N3"):
                words[name] = {k: (np.mean(wk[k], axis=0), np.var(wk[k], axis=0, ddof=1)) for k in (3, 4)}
                runs[name] = (np.mean(rn, axis=0), np.var(rn, axis=0, ddof=1))
        j2_rows.append(row)
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(j2_rows).to_csv(os.path.join(out_dir, "j2.csv"), index=False)
    wrows = []
    for k in (3, 4):
        codes = canonical_codes(k, A)
        o = words["obs"][k][codes]
        keep = (o > 0) | (words["N3"][k][0][codes] > 0) | (words["N2"][k][0][codes] > 0)
        for code, ob, e2, v2, e3, v3 in zip(codes[keep], o[keep], words["N2"][k][0][codes][keep],
                                            words["N2"][k][1][codes][keep], words["N3"][k][0][codes][keep],
                                            words["N3"][k][1][codes][keep]):
            wrows.append({"city": city, "k": k, "word": word_name(int(code), k, A), "obs": ob,
                          "N2": e2, "N2_V": v2, "N3": e3, "N3_V": v3})
    pd.DataFrame(wrows).to_csv(os.path.join(out_dir, "words.csv"), index=False)
    rrows = []
    for li, letter in enumerate(LETTERS):
        for L in range(MAXLEN):
            rrows.append({"city": city, "letter": letter, "length": L + 1, "obs": runs["obs"][li, L],
                          "N2": runs["N2"][0][li, L], "N3": runs["N3"][0][li, L], "N3_V": runs["N3"][1][li, L]})
    pd.DataFrame(rrows).to_csv(os.path.join(out_dir, "runs.csv"), index=False)
    r = j2_rows[0]
    print(f"{city}: letters6 J2 obs {r['J2_obs']:.4f}, N2e {r['J2_N2e']:.4f}, N3 {r['J2_N3']:.4f} "
          f"(z {(r['J2_obs'] - r['J2_N3']) / r['J2_N3_sd']:+.1f}) | {time.time() - t0:.0f} s", flush=True)


# ----------------------------------------------------------------------------- aggregate
def aggregate(a):
    root = os.path.join(a.out, f"R{a.R:g}")
    cities = sorted(c for c in os.listdir(root) if os.path.exists(os.path.join(root, c, "runs.csv")))
    load = lambda f: pd.concat([pd.read_csv(os.path.join(root, c, f)) for c in cities], ignore_index=True)  # noqa: E731
    J = load("j2.csv")
    J["dN3"] = J.J2_obs - J.J2_N3
    J["z_N3"] = J.dN3 / J.J2_N3_sd
    J["rel_N3"] = J.J2_obs / J.J2_N3 - 1
    J["beyond_pairs"] = J.dN3 / (J.J2_obs - J.J2_N2e)
    TJ = J.groupby("level").agg(cities=("city", "nunique"), J2_obs=("J2_obs", "median"), J2_N2=("J2_N2", "median"),
                                J2_N2e=("J2_N2e", "median"), J2_N3=("J2_N3", "median"), rel_N3=("rel_N3", "median"),
                                above=("dN3", lambda v: int((v > 0).sum())), z_gt2=("z_N3", lambda z: int((z > 2).sum())),
                                z_lt2=("z_N3", lambda z: int((z < -2).sum())), beyond_pairs=("beyond_pairs", "median"),
                                variable=("N3_variable_streets", "median")).reset_index()
    TJ.to_csv(os.path.join(root, "_j2.csv"), index=False)
    W = load("words.csv")
    W = W[W.obs >= a.min_count]
    for nm in ("N2", "N3"):
        W[f"r_{nm}"] = W.obs / W[nm].replace(0, np.nan)
        W[f"z_{nm}"] = (W.obs - W[nm]) / np.sqrt(W[f"{nm}_V"].replace(0, np.nan))
    TW = W.groupby(["k", "word"]).agg(
        cities=("city", "nunique"), obs=("obs", "sum"), N2=("N2", "sum"), N3=("N3", "sum"),
        median_r_N3=("r_N3", "median"), above_N3=("r_N3", lambda r: float((r > 1).mean())),
        z_gt2_N3=("z_N3", lambda z: int((z > 2).sum())), z_lt2_N3=("z_N3", lambda z: int((z < -2).sum())),
        median_r_N2=("r_N2", "median"), z_gt2_N2=("z_N2", lambda z: int((z > 2).sum()))).reset_index()
    TW["pooled_N3"] = TW.obs / TW.N3
    TW["pooled_N2"] = TW.obs / TW.N2
    TW.to_csv(os.path.join(root, "_words.csv"), index=False)
    R = load("runs.csv")
    R["ge"] = R.length  # cumulative from the top: share of runs with length >= L
    rows = []
    for (c, letter), d in R.groupby(["city", "letter"]):
        d = d.sort_values("length")
        for col in ("obs", "N2", "N3"):
            d[f"{col}_ge"] = d[col][::-1].cumsum()[::-1].values
        tot = d.obs.sum()
        for _, r in d.iterrows():
            rows.append({"city": c, "letter": letter, "length": r.length, "runs": tot,
                         "obs_ge": r.obs_ge, "N2_ge": r.N2_ge, "N3_ge": r.N3_ge})
    RC = pd.DataFrame(rows)
    RC = RC[RC.runs >= 200]
    RC["r_N3"] = RC.obs_ge / RC.N3_ge.replace(0, np.nan)
    TR = RC.groupby(["letter", "length"]).agg(cities=("city", "nunique"), obs_ge=("obs_ge", "sum"),
                                              N2_ge=("N2_ge", "sum"), N3_ge=("N3_ge", "sum"),
                                              median_r_N3=("r_N3", "median"),
                                              above_N3=("r_N3", lambda r: float((r > 1).mean()))).reset_index()
    TR["pooled_N3"] = TR.obs_ge / TR.N3_ge
    TR["pooled_N2"] = TR.obs_ge / TR.N2_ge
    TR.to_csv(os.path.join(root, "_runs.csv"), index=False)
    # report
    lines = [f"{len(cities)} cities, sites R = {a.R:g} m; alphabet " +
             ", ".join(f"{k} = {v}" for k, v in LETTER_NAME.items())]
    lines.append("\nJ2 = I(X[i-2]; X[i] | X[i-1]), medians across cities")
    for _, r in TJ.iterrows():
        lines.append(f"  [{r.level}] obs {r.J2_obs:.4f} | N2 {r.J2_N2:.4f} | N2e {r.J2_N2e:.4f} | N3 {r.J2_N3:.4f} | "
                     f"obs/N3 - 1 = {r.rel_N3:+.1%}; obs > N3 in {r.above}/{r.cities} (z>2 {r.z_gt2}, z<-2 {r.z_lt2}); "
                     f"N3 rearranges {r.variable:.0%} of streets")
    for k in (3, 4):
        t = TW[(TW.k == k) & (TW.cities >= a.min_cities)]
        lines.append(f"\n{k}-site words in >= {a.min_cities} cities: {len(t)}; enriched against N3 (z > 2) in at least "
                     f"half of their cities: {int((t.z_gt2_N3 >= t.cities / 2).sum())}; depleted (z < -2) in at least "
                     f"half: {int((t.z_lt2_N3 >= t.cities / 2).sum())}")
        for label, s in (("most enriched against N3", t.sort_values("pooled_N3", ascending=False).head(12)),
                         ("most depleted against N3", t.sort_values("pooled_N3").head(8))):
            lines.append(f"  {label}:")
            for _, r in s.iterrows():
                lines.append(f"    {r.word:9s} obs/N3 {r.pooled_N3:.3f} (z>2 in {r.z_gt2_N3}, z<-2 in {r.z_lt2_N3} of "
                             f"{r.cities}; above 1 in {r.above_N3:.0%}) | obs/N2 {r.pooled_N2:.2f} | n {int(r.obs):,}")
    lines.append("\nrun lengths: runs of length >= L, observed / N3 (pooled; cities above 1); N3 fixes the number of"
                 " runs and their mean length")
    for letter in LETTERS:
        t = TR[TR.letter == letter].set_index("length")
        cells = [f"L>={L}: {t.loc[L, 'pooled_N3']:.3f} ({t.loc[L, 'above_N3']:.0%})" for L in range(2, MAXLEN + 1)
                 if L in t.index and t.loc[L, "N3_ge"] > 0]
        lines.append(f"  {letter}: " + " | ".join(cells))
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
    ap.add_argument("--out", default="data/output/revision/phrases")
    ap.add_argument("--R", type=float, default=3.0)
    ap.add_argument("--reps", type=int, default=10, help="N2 and N2e shuffles")
    ap.add_argument("--reps-n3", dest="reps_n3", type=int, default=8, help="N3 shuffles, six letters")
    ap.add_argument("--reps-n3-l1", dest="reps_n3_l1", type=int, default=4, help="N3 shuffles, level 1")
    ap.add_argument("--min-count", dest="min_count", type=int, default=20,
                    help="aggregate: observed words a city needs for the word to count there")
    ap.add_argument("--min-cities", dest="min_cities", type=int, default=20)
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
