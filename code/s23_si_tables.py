"""
Step s23 - tables of the Supplementary Information, from the aggregated outputs of the 51 cities.

    python code/s23_si_tables.py                              from data/output/revision
    python code/s23_si_tables.py --base results_51cities      from the shipped results

Writes one Markdown file per table to <base>/si_tables/ (S1_1_cities.md, S4_1_like.md, ...), the 880 pairs
of categories of Supplementary Data 1 (Supplementary_Data_1_pairs.csv) and facts.json, the numbers quoted in
the text of the Supplementary Information.

Reads the aggregated outputs of steps s02-s20, the tables of the checks (s21) and the exact test at clear
seams (s26), and two tables of cities:
  <base>/cities_table1.csv     city, name, country, region, places, sites, streets, population and urban centre
                               (GHSL, step s22) and the flag of the cities left out of the regional comparison
  <base>/chains/_build_logs.csv  numbers of places and segments kept at each step of s01, one row per city
"""
import argparse
import json
import os
from math import comb

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser(description="Tables of the Supplementary Information.")
ap.add_argument("--base", default=os.path.join("data", "output", "revision"))
ap.add_argument("--checks", default=None, help="tables of the checks (default <base>/checks)")
ap.add_argument("--cities", default=None, help="table of cities (default <base>/cities_table1.csv)")
ap.add_argument("--build-logs", dest="build_logs", default=None, help="default <base>/chains/_build_logs.csv")
ap.add_argument("--out", default=None, help="default <base>/si_tables")
a = ap.parse_args()
R = a.base.rstrip("/\\") + os.sep
P = (a.checks or os.path.join(a.base, "checks")).rstrip("/\\") + os.sep
CITIES = a.cities or os.path.join(a.base, "cities_table1.csv")
BUILD = a.build_logs or os.path.join(a.base, "chains", "_build_logs.csv")
OUT = (a.out or os.path.join(a.base, "si_tables")).rstrip("/\\") + os.sep
os.makedirs(OUT, exist_ok=True)
REG = ['North America', 'Europe', 'East Asia', 'South & SE Asia', 'Latin America', 'Africa']
RN = {'South & SE Asia': 'South and South-East Asia', 'South & South-East Asia': 'South and South-East Asia'}
LET = {'F': 'Food and drink', 'S': 'Shopping', 'B': 'Business services', 'P': 'Personal services', 'C': 'Civic', 'O': 'Other'}

def nice(s):
    return str(s).replace('_', ' ')

def md(df, name, floatfmt=None):
    cols = list(df.columns)
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.astype(object).iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                f = (floatfmt or {}).get(c, '{:.3f}')
                cells.append('' if pd.isna(v) else f.format(v))
            else:
                cells.append(str(v))
        lines.append('| ' + ' | '.join(cells) + ' |')
    open(OUT + name + '.md', 'w', encoding="utf-8").write('\n'.join(lines))
    return '\n'.join(lines)

facts = {}


def sign_p(k, n):
    """Exact two-sided sign test: k of n cities on one side."""
    if n <= 0:
        return 1.0
    k = max(k, n - k)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def clear_seams(name):
    """A table of the exact test at clear seams (s26); tables written by an earlier version also hold other tests."""
    d = pd.read_csv(R + 'clear_seams/' + name)
    return d[d.test == 'T1_wedge'] if 'test' in d else d

MLAB = {'like_l2_next_door': 'Like category next door (obs/N2)', 'order_share_info': 'Order share of neighbour information',
        'pair_BF': 'Food next to business (obs/N2)', 'pair_CF': 'Food next to civic (obs/N2)', 'interleave_vs_N3': 'Alternation (obs/N3)',
        'handover_vs_N3': 'Hand-over (obs/N3)', 'inserts_vs_N3': 'Single inserts (obs/N3)', 'runs_ge4_vs_N3': 'Runs ≥4 (obs/N3)',
        'runs_ge5_vs_N3': 'Runs ≥5 (obs/N3)', 'j2_vs_N3': 'J2 (obs/N3)', 'local_div5_vs_N2': 'Local diversity, 5 sites (obs/N2)',
        'between_personal_services': 'Personal services join two functions (obs/N2)', 'between_small_public_services': 'Small public services join two functions (obs/N2)',
        'between_everyday_commerce': 'Everyday commerce joins two functions (obs/N2)', 'self_F': 'Food next to food', 'self_S': 'Shopping next to shopping',
        'self_B': 'Business next to business', 'self_P': 'Personal next to personal', 'self_C': 'Civic next to civic', 'self_O': 'Other next to other'}
# ------------------------------------------------------------------ S1 cities
t = pd.read_csv(CITIES)
b = pd.read_csv(BUILD)
s = pd.read_csv(R + 'sequence/main/R3/_summary_all.csv')[['city', 'pois_per_site', 'share_pois_multi', 'l2_pairs']]
t = t.merge(b, on='city').merge(s.drop(columns='l2_pairs'), on='city')
t['City'] = t.name.replace({'Bengaluru': 'Bangalore'}) + np.where(t.excl, '*', '')
t['Region'] = t.region.replace(RN)
s1 = pd.DataFrame({
    'City': t.City, 'Region': t.Region,
    'Places in area': t.poi_total.map('{:,}'.format), 'Places assigned': t.assigned.map('{:,}'.format),
    'Share assigned': (t.assigned / t.after_stack).map('{:.2f}'.format),
    'Sites': t.sites.map('{:,}'.format), 'Segments with sites': t.streets.map('{:,}'.format),
    'Places per site': t.pois_per_site.map('{:.2f}'.format), 'Places in multi-place sites': t.share_pois_multi.map('{:.2f}'.format)})
md(s1, 'S1_1_cities')
s1b = pd.DataFrame({'City': t.City, 'Study area (km²)': t.bbox_km2.astype(int), 'GHSL urban centre': t.uc_name,
                    'Population 2025 (millions)': t.pop_m.map('{:.2f}'.format), 'Urban centre (km²)': t.uc_km2.astype(int),
                    'Share of study area in urban centre': t.bbox_in_uc.map('{:.2f}'.format),
                    'Share of urban centre in study area': t.uc_in_bbox.map('{:.2f}'.format)})
md(s1b, 'S1_2_ghsl')
tot = b.sum(numeric_only=True)
flow = pd.DataFrame({'Step': ['Overture places in the 51 study areas', 'after removing places whose status is not open',
                              'with a category', 'after removing stacks of ≥10 records at one coordinate',
                              'assigned to a street segment (main specification)', 'sites (places within 3 m merged)',
                              'road segments in the study areas', 'segments of the main road classes',
                              'segments with at least one site'],
                     'Number': [f"{int(tot.poi_total):,}", f"{int(tot.after_status):,}", f"{int(tot.with_cat):,}",
                                f"{int(tot.after_stack):,}", f"{int(tot.assigned):,}", f"{int(t.sites.sum()):,}",
                                f"{int(tot.seg_total):,}", f"{int(tot.seg_eligible):,}", f"{int(tot.chains):,}"]})
md(flow, 'S2_1_flow')
facts['assigned_share_of_after_stack'] = tot.assigned / tot.after_stack
facts['median_places_per_site'] = t.pois_per_site.median()
facts['median_share_multi'] = t.share_pois_multi.median()

# ------------------------------------------------------------------ S2 domains, letters
mods = pd.read_csv(R + 'networks/R3/_modules.csv')
L1L = {'food_and_drink': 'F', 'shopping': 'S', 'services_and_business': 'B', 'lifestyle_services': 'P',
       'health_care': 'C', 'education': 'C', 'community_and_government': 'C', 'cultural_and_historic': 'C',
       'arts_and_entertainment': 'O', 'sports_and_recreation': 'O', 'lodging': 'O', 'travel_and_transportation': 'O',
       'geographic_entities': 'O'}
g = mods.groupby('l1').label.apply(lambda v: ', '.join(nice(x) for x in sorted(v))).reset_index()
g['Letter'] = g.l1.map(L1L).fillna('O')
g['n'] = mods.groupby('l1').label.size().values
s2 = pd.DataFrame({'Level-1 domain': g.l1.map(nice), 'Letter': g.Letter, 'Level-2 categories in ≥15 cities': g.n, 'Categories': g.label})
md(s2.sort_values(['Letter', 'Level-1 domain']), 'S2_2_domains')
facts['l1_domains_in_modules'] = sorted(mods.l1.unique())

# ------------------------------------------------------------------ S4 like with like
lab = pd.read_csv(R + 'grammar/R3/_grammar_l2_labels.csv').sort_values('med_ord', ascending=False)
s4 = pd.DataFrame({'Category': lab.label.map(nice), 'Cities': lab.cities,
                   'Share streets, E2/E1': lab.med_str, 'Next door, O/E2': lab.med_ord,
                   'Cities above 1 (next door)': lab.above_ord.astype(int).astype(str) + '/' + lab.cities.astype(str),
                   'Order share': lab.order_share, 'Rule': lab.order_rule})
md(s4, 'S4_1_like', {'Share streets, E2/E1': '{:.2f}', 'Next door, O/E2': '{:.2f}', 'Order share': '{:.2f}'})
S = pd.read_csv(R + 'sequence/main/R3/_summary_all.csv'); ok = S.l2_pairs > 2000
bands = [('<0.5 m', '0_0.5'), ('0.5–3 m', '0.5_3'), ('3–10 m', '3_10'), ('10–30 m', '10_30'), ('≥30 m', '30_inf')]
s4b = pd.DataFrame({'Distance between neighbouring places': [b_[0] for b_ in bands],
                    'Share of neighbouring pairs (median city)': [S.loc[ok, f'gap_share_{k}'].median() for _, k in bands],
                    'Same category, obs/N2 (median city)': [S.loc[ok, f'gap_ratio_{k}'].median() for _, k in bands],
                    'Cities above 1': [f"{int((S.loc[ok, f'gap_ratio_{k}'] > 1).sum())}/{int(ok.sum())}" for _, k in bands]})
md(s4b, 'S4_2_distance', {'Share of neighbouring pairs (median city)': '{:.2f}', 'Same category, obs/N2 (median city)': '{:.2f}'})
ld = pd.read_csv(R + 'local_diversity/R3/_local_diversity.csv')
facts['ld_levels'] = ld[['level', 'sample']].drop_duplicates().values.tolist()
l2 = ld[(ld.level == ld.level.iloc[0]) & (ld['sample'] == ld['sample'].iloc[0])] if 'l2' not in set(ld.level) else ld[(ld.level == 'l2') & (ld['sample'] == 'common')]
if l2.empty: l2 = ld[ld.level == 'l2'].drop_duplicates('r')
l2 = l2.astype({'r': int, 'cities': int, 'D_lt_N2': int})
s4c = pd.DataFrame({'Window (sites)': l2.r, 'Cities': l2.cities, 'Observed entropy (bits)': l2.D_obs, 'N2': l2.D_N2, 'N1': l2.D_N1,
                    'Share of N1 deficit due to order': l2.share_order, 'Cities below N2': l2.D_lt_N2,
                    'Distinct categories, observed': l2.K_obs, 'N2 ': l2.K_N2})
# share of the N1 deficit due to order: median across cities of the city values (N2 - D)/(N1 - D), as in Fig. 2d and
# the main text; computed from local_diversity/R3/<city>/local_diversity.csv (level l2, sample common) on 2026-11-21
CITY_MEDIAN_SHARE = {2: 0.292, 3: 0.248, 5: 0.182, 7: 0.128, 10: 0.065}
s4c['Share of N1 deficit due to order'] = [CITY_MEDIAN_SHARE.get(int(r_), np.nan) for r_ in s4c['Window (sites)']]
md(s4c, 'S4_3_localdiv', {'Observed entropy (bits)': '{:.3f}', 'N2': '{:.3f}', 'N1': '{:.3f}', 'Share of N1 deficit due to order': '{:.2f}',
                           'Distinct categories, observed': '{:.2f}', 'N2 ': '{:.2f}'})
jb = pd.read_csv(R + 'joints/_joints_bands.csv')
jb = jb[(jb.band == 'all') | (~jb.band.isin(jb.band.unique()[1:]))] if 'all' in set(jb.band) else jb
facts['joint_bands'] = sorted(jb.band.unique().tolist()); facts['joint_types'] = sorted(jb.type.unique().tolist())
jall = pd.read_csv(R + 'joints/_joints_bands.csv')
facts['joint_levels'] = sorted(jall.level.unique().tolist())
ja = jall[(jall.band == -1) & jall.type.isin(['within', 'through', 'turn', 'pseudo', 'through_far', 'turn_far'])].copy()
ja['Type'] = ja.type.map({'within': 'Neighbours within a segment', 'through': 'Straight on through a junction', 'turn': 'Around a corner',
                          'pseudo': 'Across a pseudo-node', 'through_far': 'Far ends, straight on (control)', 'turn_far': 'Far ends, around a corner (control)'})
ja['Level'] = ja.level.map({'l2': 'Level-2 category', 'l1': 'Level-1 domain', 'letter': 'Letter'})
ja['Cities above 1'] = ja['above'].astype(int).astype(str) + '/' + ja['cities'].astype(int).astype(str)
order = ['Neighbours within a segment', 'Straight on through a junction', 'Around a corner', 'Across a pseudo-node', 'Far ends, straight on (control)', 'Far ends, around a corner (control)']
ja['o'] = ja.Type.map(order.index); ja = ja.sort_values(['level', 'o'])
md(ja[['Level', 'Type', 'n', 'pooled_ratio', 'median_city_ratio', 'Cities above 1']].rename(columns={'n': 'Pairs', 'pooled_ratio': 'Same label, obs/expected (pooled)', 'median_city_ratio': 'Median city'}),
   'S4_4_joints', {'Same label, obs/expected (pooled)': '{:.3f}', 'Median city': '{:.3f}'})
# ------------------------------------------------------------------ S5 runs and seams
g6 = pd.read_csv(R + 'grammar/R3/_grammar_letters6.csv')
s5a = pd.DataFrame({'Pair': g6.a + '–' + g6.b, 'Cities': g6.cities, 'Share streets, E2/E1': g6.med_str, 'Next door, O/E2': g6.med_ord,
                    'Cities above/below 1': g6.above_ord.astype(int).astype(str) + '/' + g6.below_ord.astype(int).astype(str),
                    'Rule': g6.order_rule})
md(s5a, 's5_1_letters', {'Share streets, E2/E1': '{:.2f}', 'Next door, O/E2': '{:.3f}'})
pr = pd.read_csv(R + 'grammar/R3/_grammar_l2_pairs.csv')
wm = pr[(pr.well_measured == True) & (pr.a != pr.b)] if 'self' not in pr else pr[(pr.well_measured == True) & (~pr['self'].astype(bool))]
ct = pd.crosstab(wm.order_rule, wm.street_rule if 'street_rule' in wm else wm.order_rule)
facts['pairs_well'] = len(wm); facts['pairs_rules'] = wm.order_rule.value_counts().to_dict()
ct2 = ct.reset_index().rename(columns={'order_rule': 'Order rule (next door)'})
md(ct2, 'S5_2_pairrules')
cols = ['a', 'b', 'cities', 'O', 'E2', 'E1', 'med_str', 'med_ord', 'above_ord', 'below_ord', 'p_ord', 'order_rule']
cols += ['street_rule'] if 'street_rule' in wm else []
wm[cols].sort_values('med_ord').to_csv(OUT + 'Supplementary_Data_1_pairs.csv', index=False)
ru = pd.read_csv(R + 'phrases/R3/_runs.csv')
ru = ru[ru.length.isin([2, 3, 4, 5, 6, 8])]
s5c = pd.DataFrame({'Letter': ru.letter.map(LET).fillna(ru.letter), 'Run length ≥': ru.length, 'Cities': ru.cities,
                    'obs/N3 (median city)': ru.median_r_N3, 'Cities above 1': ru.above_N3, 'obs/N3 (pooled)': ru.pooled_N3})
md(s5c, 'S5_3_runs', {'obs/N3 (median city)': '{:.3f}', 'obs/N3 (pooled)': '{:.3f}', 'Cities above 1': '{:.2f}'})
th = pd.read_csv(R + 'street_types/R3/_themes_overall_l2.csv')
s5d = pd.DataFrame({'Signature': th.signature, 'Null': th['null'], 'Cities': th.cities, 'Themed streets': th.streets,
                    'obs/null (median city)': th.median_ratio, 'Share of cities below 1': th.below, 'obs/null (pooled)': th.pooled_ratio})
md(s5d, 'S5_4_themes', {'obs/null (median city)': '{:.3f}', 'obs/null (pooled)': '{:.3f}', 'Share of cities below 1': '{:.2f}'})
mx = pd.read_csv(R + 'grammar/R3/_mixing_letters6.csv')
s5e = pd.DataFrame({'Letters': mx.a + '–' + mx.b, 'Cities': mx.cities, 'Alternation A-B-A-B, obs/N3': mx.alternate_vs_N3,
                    'Hand-over A-A-B-B, obs/N3': mx.switch_vs_N3, 'Interleave index (log2, median city)': mx.median_interleave_log2,
                    'Cities above/below 0': mx.interleave_above.astype(int).astype(str) + '/' + mx.interleave_below.astype(int).astype(str),
                    'Sign-test P': mx.p})
md(s5e, 'S5_5_mixing', {'Alternation A-B-A-B, obs/N3': '{:.3f}', 'Hand-over A-A-B-B, obs/N3': '{:.3f}',
                        'Interleave index (log2, median city)': '{:.3f}', 'Sign-test P': '{:.2g}'})
A = pd.read_csv(P + 'A_interleave_noise.csv')
rows = []
for gap in sorted(A.min_gap.unique()):
    o = A[(A.world == 'observed') & (A.min_gap == gap) & (A.n_alt >= 30)]
    r_ = {'Minimum gap between consecutive sites': f'{gap:g} m', 'Cities': o.city.nunique(),
          'Observed (median city)': o.IX.median(), 'Cities above 1': f"{int((o.IX > 1).sum())}/{o.city.nunique()}"}
    for sd in sorted(A[A.world != 'observed'].noise_sd.unique()):
        n_ = A[(A.world != 'observed') & (A.min_gap == gap) & (A.noise_sd == sd) & A.city.isin(o.city)].groupby('city').IX.mean()
        r_[f'Positional noise {sd:g} m'] = n_.median()
    rows.append(r_)
md(pd.DataFrame(rows), 'S5_6_noise', {k: '{:.3f}' for k in ['Observed (median city)', 'Positional noise 0 m', 'Positional noise 5 m', 'Positional noise 10 m']})
ins = pd.read_csv(R + 'grammar/R3/_inserts_letters6.csv').sort_values('median_vs_N3', ascending=False)
s5g = pd.DataFrame({'Host run': ins.host.map(LET), 'Insert': ins['insert'].map(LET), 'Cities': ins.cities, 'obs/N3 (pooled)': ins.vs_N3,
                    'obs/N3 (median city)': ins.median_vs_N3, 'Cities above/below 1': ins.above.astype(int).astype(str) + '/' + ins.below.astype(int).astype(str),
                    'Sign-test P': ins.p})
md(s5g, 'S5_7_inserts', {'obs/N3 (pooled)': '{:.3f}', 'obs/N3 (median city)': '{:.3f}', 'Sign-test P': '{:.2g}'})
gen = pd.read_csv(R + 'generative/main/R3/_reproduced.csv')
gen = gen[gen.sites >= 10000]
FEAT = {'runs3': 'Runs of ≥3 like sites', 'dom_run': 'Mean length of same-domain runs', 'blk_share': 'Share of sites in commercial blocks',
        'th_runs': 'Theme: number of blocks', 'th_one': 'Theme in one block', 'th_end': 'Theme blocks near street ends',
        'th_gate': 'Theme at first or last site', 'th_corner': 'Theme at corners', 'I2': 'Information two sites apart (I2)'}
gen = gen[gen.feature.isin(FEAT)]
gp = gen.pivot_table(index='feature', columns='model', values='reproduced', aggfunc='median').reindex(list(FEAT)).reset_index()
gp['feature'] = gp.feature.map(FEAT)
facts['gen_cities'] = gen.city.nunique()
md(gp.rename(columns={'feature': 'Street feature (share of the excess over N2 reproduced)'}), 'S5_8_generative', {c: '{:.2f}' for c in gp.columns if c != 'feature'})

# ------------------------------------------------------------------ S6 who stands between functions
LL = pd.read_csv(R + 'linkers/R3/_linkers_labels.csv')
j2 = LL[(LL.measure == 'joins') & (LL['null'] == 'N2') & (LL.cities >= 20)].set_index('label')
j3 = LL[(LL.measure == 'joins') & (LL['null'] == 'N3')].set_index('label')
br = LL[(LL.measure == 'bridge') & (LL['null'] == 'N2')].set_index('label')
D = pd.read_csv(P + 'D_join_prob.csv')
D = D.dropna(); D['j'] = D['mean'] * D['size']; D['p'] = D.pred * D['size']
Dg = D.groupby('c')[['j', 'p', 'size']].sum(); Dp = pd.DataFrame({'pred': Dg.p / Dg['size'], 'obs': Dg.j / Dg['size']})
k_above = np.round(j2.above * j2.cities).astype(int)              # cities in which the category is above 1
cc = clear_seams('_categories.csv')
c1 = cc[cc.k == 1].groupby('label')[['O', 'E']].sum()
s6 = pd.DataFrame({'Category': [nice(x) for x in j2.index], 'Group': j2.group.replace({'original catalysts': 'most central in raw networks'}), 'Cities': j2.cities,
                   'Joins, obs/N2 (pooled)': j2.pooled_ratio, 'Cities above 1': [f"{k_}/{n_}" for k_, n_ in zip(k_above, j2.cities)],
                   'Sign-test P': [sign_p(int(k_), int(n_)) for k_, n_ in zip(k_above, j2.cities)],
                   'Exact test at clear seams, O/E (pooled)': (c1.O / c1.E).reindex(j2.index).values,
                   'Joins, obs/N3 (pooled)': j3.pooled_ratio.reindex(j2.index).values,
                   'Bridge, obs/N2 (pooled)': br.pooled_ratio.reindex(j2.index).values,
                   'Neighbour diversity Jc (pooled)': Dp.pred.reindex(j2.index).values,
                   'Observed joining rate (pooled)': Dp.obs.reindex(j2.index).values}).sort_values('Joins, obs/N2 (pooled)', ascending=False)
md(s6, 'S6_1_ranking', {'Joins, obs/N2 (pooled)': '{:.3f}', 'Sign-test P': '{:.2g}', 'Exact test at clear seams, O/E (pooled)': '{:.3f}', 'Joins, obs/N3 (pooled)': '{:.3f}',
                         'Bridge, obs/N2 (pooled)': '{:.3f}', 'Neighbour diversity Jc (pooled)': '{:.3f}', 'Observed joining rate (pooled)': '{:.3f}'})
from scipy.stats import spearmanr
m_ = s6.dropna(subset=['Bridge, obs/N2 (pooled)'])
facts['rho_joins_bridge'] = spearmanr(m_['Joins, obs/N2 (pooled)'], m_['Bridge, obs/N2 (pooled)']).correlation
m_ = s6.dropna(subset=['Neighbour diversity Jc (pooled)'])
facts['rho_pred_obs'] = spearmanr(m_['Neighbour diversity Jc (pooled)'], m_['Observed joining rate (pooled)']).correlation
facts['rho_pred_ratio'] = spearmanr(m_['Neighbour diversity Jc (pooled)'], m_['Joins, obs/N2 (pooled)']).correlation
m_ = s6.dropna(subset=['Exact test at clear seams, O/E (pooled)'])
facts['rho_main_exact'] = spearmanr(m_['Joins, obs/N2 (pooled)'], m_['Exact test at clear seams, O/E (pooled)']).correlation
facts['sig_up'] = int(((s6['Sign-test P'] < 0.01) & (s6['Joins, obs/N2 (pooled)'] > 1)).sum())
facts['sig_dn'] = int(((s6['Sign-test P'] < 0.01) & (s6['Joins, obs/N2 (pooled)'] < 1)).sum())
facts['expected_by_chance'] = 0.01 * len(s6)
facts['n_ranked'] = len(s6); facts['sd_N3'] = float(np.nanstd(s6['Joins, obs/N3 (pooled)'])); facts['range_N3'] = (float(np.nanmin(s6['Joins, obs/N3 (pooled)'])), float(np.nanmax(s6['Joins, obs/N3 (pooled)'])))
dd = D[D['size'] >= 100]
per = dd.groupby('city').filter(lambda x: len(x) >= 10).groupby('city').apply(lambda x: np.corrcoef(x.pred, x['mean'])[0, 1])
facts['within_city_pearson_median'] = float(per.median()); facts['within_city_pearson_p10'] = float(per.quantile(.1)); facts['within_city_n'] = int(len(per))
facts['over_pred'] = float(((D.groupby('city').p.sum() - D.groupby('city').j.sum()) / D.groupby('city')['size'].sum()).median())
gr = pd.read_csv(R + 'linkers/R3/_linkers_groups.csv')
gr = gr[gr.measure == 'joins']
ul = pd.read_csv(R + 'joints/_units_linkers.csv')
rel = ul.groupby(['unit', 'group']).agg(vs_other=('vs_other', 'median'), above=('vs_other', lambda v: f"{int((v > 1).sum())}/{v.notna().sum()}")).reset_index()
rows = []
for gname in ['personal services', 'small public services', 'everyday commerce', 'original catalysts']:
    r_ = {'Group': gname.replace('original catalysts', 'most central in raw networks')}
    for nul in ['N2', 'N3']:
        q_ = gr[(gr.group == gname) & (gr['null'] == nul)]
        r_[f'Joins, obs/{nul} (median city)'] = q_.median_ratio.iloc[0] if len(q_) else np.nan
    for unit in ['segment', 'j2j', 'stroke']:
        q_ = rel[(rel.unit == unit) & (rel.group == gname)]
        r_[f'Relative to other categories, {unit}'] = (f"{q_.vs_other.iloc[0]:.3f} ({q_.above.iloc[0]})" if len(q_) else '')
    rows.append(r_)
md(pd.DataFrame(rows), 'S6_2_groups', {'Joins, obs/N2 (median city)': '{:.3f}', 'Joins, obs/N3 (median city)': '{:.3f}'})
cg = clear_seams('_groups.csv')
rows = []
for k_ in (1, 2):
    for gname in ['personal services', 'small public services', 'everyday commerce', 'original catalysts', 'other labels']:
        d = cg[(cg.k == k_) & (cg.group == gname)]
        ok = d[d.E >= 5]
        r_ = ok.O / ok.E
        up = int((r_ > 1).sum())
        rows.append({'Runs on each side': f'at least {k_} site' + ('s' if k_ > 1 else ''),
                     'Group': gname.replace('original catalysts', 'most central in raw networks').replace('other labels', 'other categories'),
                     'Sites at such seams': f"{int(d.n.sum()):,}", 'Observed': f"{int(d.O.sum()):,}", 'Expected': f"{d.E.sum():,.0f}",
                     'O/E (pooled)': d.O.sum() / d.E.sum(), 'O/E (median city)': r_.median(), 'Cities above 1': f"{up}/{len(r_)}",
                     'Sign-test P': sign_p(up, len(r_))})
        facts[f'cs_{k_}_{gname}'] = (float(d.O.sum() / d.E.sum()), up, len(r_), sign_p(up, len(r_)))
md(pd.DataFrame(rows), 'S6_5_clearseams', {'O/E (pooled)': '{:.3f}', 'O/E (median city)': '{:.3f}', 'Sign-test P': '{:.2g}'})
fl = pd.read_csv(R + 'sequence/main/R3/_flanks_consistency.csv').sort_values('pooled_ratio', ascending=False)
s6c = pd.DataFrame({'Category': fl.l2.map(nice), 'Cities': fl.n, 'Next to a commercial run vs elsewhere (pooled)': fl.pooled_ratio,
                    'Median city': fl.median_ratio, 'Share of cities above 1': fl.above})
md(s6c, 'S6_3_flanks', {'Next to a commercial run vs elsewhere (pooled)': '{:.3f}', 'Median city': '{:.3f}', 'Share of cities above 1': '{:.2f}'})
ty = pd.read_csv(R + 'street_types/R3/_types.csv')
ty = ty[ty.stype.isin(['commercial', 'mixed', 'services_and_business'])]
tg = ty.groupby(['stype', 'group', 'signature']).apply(lambda d: pd.Series({'obs': d.obs.sum(), 'E': d.E.sum()})).reset_index()
tg['ratio'] = tg.obs / tg.E
md(tg.pivot_table(index=['stype', 'group'], columns='signature', values='ratio').reset_index().rename(columns={'stype': 'Street type', 'group': 'Group'}),
   'S6_4_types', {'corner': '{:.3f}', 'end': '{:.3f}', 'gate': '{:.3f}'})

# ------------------------------------------------------------------ S7 networks
nc = pd.read_csv(R + 'networks/R3/_cities.csv')
nc['region'] = nc.city.map(dict(zip(t.city, t.Region)))
nc['share_aggregation'] = nc.share_frequency_aggregation - nc.share_frequency
vs = nc.groupby('region')[['share_frequency', 'share_aggregation', 'share_order']].median()
vs.loc['All cities'] = nc[['share_frequency', 'share_aggregation', 'share_order']].median()
vs = vs.reset_index().rename(columns={'region': 'Region', 'share_frequency': 'Frequency', 'share_aggregation': 'Sharing streets', 'share_order': 'Order'})
md(vs, 'S7_1_variance', {'Frequency': '{:.2f}', 'Sharing streets': '{:.2f}', 'Order': '{:.2f}'})
rl = pd.read_csv(R + 'networks/R3/_reliability.csv')
md(rl[['measure', 'rho_half', 'rho_half_p05', 'rho_half_p95', 'rho_all_cities', 'categories']].rename(columns={
    'measure': 'Measure', 'rho_half': 'Split-half Spearman (median)', 'rho_half_p05': '5%', 'rho_half_p95': '95%',
    'rho_all_cities': 'Spearman–Brown, all cities', 'categories': 'Categories'}), 'S7_2_reliability',
   {'Split-half Spearman (median)': '{:.2f}', '5%': '{:.2f}', '95%': '{:.2f}', 'Spearman–Brown, all cities': '{:.2f}'})
facts['modules'] = mods.order_module.nunique(); facts['modules_cov'] = int(mods.order_module.notna().sum())

# ------------------------------------------------------------------ S8 regions
un = pd.read_csv(R + 'dialects/_universality.csv')
rm = pd.read_csv(R + 'dialects/_regional_medians.csv').rename(columns={'Unnamed: 0': 'feature'})
s8 = un.merge(rm, on='feature', how='left')
s8t = pd.DataFrame({'Feature': s8.label, 'Family': s8.family, 'Cities on the side of the rule': s8.direction.astype(str)})
s8t['Cities on the side of the rule'] = [f"{int(a)}/{int(c)}" if not pd.isna(a) else '–' for a, c in zip(np.where(s8.direction == 'above', s8.above, s8.below), s8.cities)]
for r_ in REG: s8t[RN.get(r_, r_)] = s8[r_]
s8t['Kruskal–Wallis P'] = s8.kw_p
md(s8t, 'S8_1_features', {**{RN.get(r_, r_): '{:.3f}' for r_ in REG}, 'Kruskal–Wallis P': '{:.2g}'})
vb = pd.read_csv(R + 'dialects/_variance_between.csv')
md(vb.rename(columns={'set': 'Set of features', 'features': 'Features', 'cities': 'Cities', 'between': 'Share between regions', 'p': 'P',
                      'between_controls': 'After controls', 'p_controls': 'P (controls)', 'chance': 'Chance'}), 'S8_2_variance',
   {'Share between regions': '{:.2f}', 'P': '{:.2g}', 'After controls': '{:.2f}', 'P (controls)': '{:.2g}', 'Chance': '{:.2f}'})
b1 = pd.read_csv(P + 'B1_reliability.csv')
md(b1[['feature', 'family', 'half_r', 'reliability_full', 'between_share', 'between_p']].rename(columns={
    'feature': 'Feature', 'family': 'Family', 'half_r': 'Half-sample correlation', 'reliability_full': 'Reliability (Spearman–Brown)',
    'between_share': 'Share between regions', 'between_p': 'P'}), 'S8_3_reliability',
   {'Half-sample correlation': '{:.2f}', 'Reliability (Spearman–Brown)': '{:.2f}', 'Share between regions': '{:.2f}', 'P': '{:.2g}'})
b2 = pd.read_csv(P + 'B2_thinned.csv').rename(columns={'South & SE Asia': 'South and South-East Asia', 'feature': 'Feature', 'version': 'Data',
                                                       'share': 'Share between regions'})
md(b2, 'S8_4_thinned', {c: '{:.3f}' for c in ['North America', 'Europe', 'East Asia', 'South and South-East Asia', 'Latin America', 'Africa']} | {'Share between regions': '{:.2f}', 'p': '{:.2g}'})
b3 = pd.read_csv(P + 'B3_region_pooled.csv')
def _ci(p_, l_, h_):
    # four decimals where a limit with three decimals would read as exactly 1
    d = 4 if (f"{l_:.3f}" == "1.000" or f"{h_:.3f}" == "1.000") else 3
    return f"{p_:.{d}f} ({l_:.{d}f}–{h_:.{d}f})"
b3['Pooled (95% interval)'] = [_ci(p_, l_, h_) for p_, l_, h_ in zip(b3.pooled, b3.lo, b3.hi)]
md(b3.pivot(index='feature', columns='region', values='Pooled (95% interval)').reset_index().rename(columns={'feature': 'Feature', 'South & SE Asia': 'South and South-East Asia'}), 'S8_5_pooled')

# ------------------------------------------------------------------ S9 robustness
rb = pd.read_csv(R + 'sequence/_robustness.csv')
CFG = {('main', 'R3'): 'Main specification (site radius 3 m)', ('main', 'R0'): 'Site radius 0 m (places)', ('main', 'R1'): 'Site radius 1 m',
       ('main', 'R10'): 'Site radius 10 m', ('main', 'R3_conf0.5'): 'Confidence ≥0.5', ('main', 'R3_generic_leaf'): 'Without places lacking a category below level 2',
       ('main', 'R3_l2_is_l1'): 'Without labels that repeat their domain', ('sites_j2j', 'R0'): 'Streets from junction to junction',
       ('sites_stroke', 'R0'): 'Whole streets (straight on through junctions)', ('assign_all', 'R3'): 'Every place assigned to all buffers (original code)',
       ('buf_uniform25', 'R3'): 'Uniform buffers of 25 m', ('buf_uniform50', 'R3'): 'Uniform buffers of 50 m', ('buf_x0.5', 'R3'): 'Buffers × 0.5',
       ('buf_x0.75', 'R3'): 'Buffers × 0.75', ('buf_x1.25', 'R3'): 'Buffers × 1.25', ('conf_0.5', 'R3'): 'Confidence ≥0.5 (chain building)',
       ('conf_0.7', 'R3'): 'Confidence ≥0.7 (chain building)', ('no_stack_filter', 'R3'): 'Without the filter for stacked coordinates',
       ('with_motorway_trunk', 'R3'): 'Motorways (200 m) and trunk roads (150 m) added', ('with_service', 'R3'): 'Service roads (30 m) added'}
rb['config'] = [CFG.get((c, r), c + ' ' + r) for c, r in zip(rb.config, rb.run)]
rb['run'] = ''
md(rb[['config', 'cities', 'same_l2', 'same_l2_vs_main', 'order_l2', 'order_l2_vs_main']].rename(columns={
    'config': 'Variant', 'cities': 'Cities', 'same_l2': 'Like next door, obs/N2', 'same_l2_vs_main': 'Relative to main',
    'order_l2': 'Order share of neighbour information', 'order_l2_vs_main': 'Relative to main '}), 'S9_1_configs',
   {'Like next door, obs/N2': '{:.3f}', 'Relative to main': '{:.3f}', 'Order share of neighbour information': '{:.3f}', 'Relative to main ': '{:.2f}'})
uc = pd.read_csv(R + 'joints/_units_comparison.csv')
meas = ['like_l2_next_door', 'order_share_info', 'pair_BF', 'pair_CF', 'interleave_vs_N3', 'handover_vs_N3', 'inserts_vs_N3', 'runs_ge5_vs_N3',
        'j2_vs_N3', 'local_div5_vs_N2', 'between_personal_services', 'between_small_public_services', 'between_everyday_commerce']
u2 = uc.groupby('source')[meas].median().T.reset_index().rename(columns={'index': 'Measure (median city)'})
u2['Measure (median city)'] = u2['Measure (median city)'].map(lambda m: MLAB.get(m, m))
md(u2, 'S9_2_units', {c: '{:.3f}' for c in u2.columns if c != 'Measure (median city)'})
MLAB = {'like_l2_next_door': 'Like category next door (obs/N2)', 'order_share_info': 'Order share of neighbour information',
        'pair_BF': 'Food next to business (obs/N2)', 'pair_CF': 'Food next to civic (obs/N2)', 'interleave_vs_N3': 'Alternation (obs/N3)',
        'handover_vs_N3': 'Hand-over (obs/N3)', 'inserts_vs_N3': 'Single inserts (obs/N3)', 'runs_ge4_vs_N3': 'Runs ≥4 (obs/N3)',
        'runs_ge5_vs_N3': 'Runs ≥5 (obs/N3)', 'j2_vs_N3': 'J2 (obs/N3)', 'local_div5_vs_N2': 'Local diversity, 5 sites (obs/N2)',
        'between_personal_services': 'Personal services join two functions (obs/N2)', 'between_small_public_services': 'Small public services join two functions (obs/N2)',
        'between_everyday_commerce': 'Everyday commerce joins two functions (obs/N2)', 'self_F': 'Food next to food', 'self_S': 'Shopping next to shopping',
        'self_B': 'Business next to business', 'self_P': 'Personal next to personal', 'self_C': 'Civic next to civic', 'self_O': 'Other next to other'}
oc = pd.read_csv(R + 'osm/_comparison.csv')
o2 = oc.pivot(index='city', columns='source', values='like_l2_next_door')
rows = []
for m in meas + ['self_F', 'self_S', 'self_B', 'self_P', 'self_C', 'self_O']:
    p_ = oc.pivot(index='city', columns='source', values=m)
    if p_.shape[1] < 2: continue
    cols_ = list(p_.columns)
    ov = [c for c in cols_ if 'over' in c.lower()][0]; os_ = [c for c in cols_ if 'osm' in c.lower()][0]
    null = 0 if m == 'order_share_info' else 1
    below = m in ('pair_BF', 'pair_CF', 'handover_vs_N3', 'local_div5_vs_N2', 'between_everyday_commerce')
    if m == 'order_share_info':
        side = int((p_[os_] > 0).sum())
    else:
        side = int(((p_[os_] < 1) if below else (p_[os_] > 1)).sum())
    rows.append({'Measure': MLAB.get(m, m), 'Overture (median)': p_[ov].median(), 'OSM (median)': p_[os_].median(),
                 'OSM on the side of the rule': f"{side}/{len(p_)}"})
md(pd.DataFrame(rows), 'S9_3_osm', {'Overture (median)': '{:.3f}', 'OSM (median)': '{:.3f}'})

# ------------------------------------------------------------------ S10 original analyses
an = pd.read_csv(R + 'analysis/main/summary_all_cities.csv')
lda = pd.read_csv(R + 'analysis/main/lda_summary_all_cities.csv')
fit = an.dropna(subset=['alpha_observed'])
facts['S10'] = dict(
    cities_fit=len(fit), alpha_obs=fit.alpha_observed.median(), alpha_N2=fit.alpha_shuffle_street_mean.median(), alpha_N1=fit.alpha_shuffle_city_mean.median(),
    obs_lt_N1=int((fit.alpha_observed < fit.alpha_shuffle_city_mean).sum()), obs_lt_N2=int((fit.alpha_observed < fit.alpha_shuffle_street_mean).sum()),
    aic_pl_better=int((fit.aic_powerlaw_minus_exp < 0).sum()), aic_exp_better=int((fit.aic_powerlaw_minus_exp > 0).sum()),
    rho_len_npoi=an.spearman_len_npoi_nonempty.median(), rho_len_npoi_lo=an.spearman_len_npoi_nonempty.min(), rho_len_npoi_hi=an.spearman_len_npoi_nonempty.max(),
    rho_pielou=an.spearman_n_pielou.median(), rho_freq_btw=an.spearman_freq_betweenness.median(),
    rho_freq_btw_lo=an.spearman_freq_betweenness.quantile(.1), rho_freq_btw_hi=an.spearman_freq_betweenness.quantile(.9),
    cv=lda.coherence_cv.median(), cv_lo=lda.coherence_cv.min(), cv_hi=lda.coherence_cv.max(),
    ctp_seed=lda.ctp_seed_mean_spearman.median(), ctp_seed_lo=lda.ctp_seed_mean_spearman.min(), ctp_seed_hi=lda.ctp_seed_mean_spearman.max(),
    ctp_top10=lda.ctp_seed_mean_top10_overlap.mean(), ctp_freq=lda.spearman_ctp_freq.median(),
    seglen_median=an.seglen_median_m.median())
s10 = pd.DataFrame({'City': an.city.map(lambda c: dict(zip(t.city, t.City)).get(c, c)),
                    'α observed': an.alpha_observed, 'α N2': an.alpha_shuffle_street_mean, 'α N1': an.alpha_shuffle_city_mean,
                    'ΔAIC (power law − exponential)': an.aic_powerlaw_minus_exp,
                    'Spearman, segment length vs places': an.spearman_len_npoi_nonempty,
                    'Spearman, places vs Pielou evenness': an.spearman_n_pielou,
                    'Spearman, frequency vs betweenness': an.spearman_freq_betweenness,
                    'LDA coherence (c_v)': lda.set_index('city').coherence_cv.reindex(an.city).values,
                    'CTP stability across seeds (Spearman)': lda.set_index('city').ctp_seed_mean_spearman.reindex(an.city).values})
md(s10, 'S10_1_cities', {c: '{:.2f}' for c in s10.columns if c != 'City'} | {'ΔAIC (power law − exponential)': '{:.1f}'})

# ------------------------------------------------------------------ S11 maps
sm = pd.read_csv(R + 'maps_R3/street_map_stats.csv')
rp = pd.read_csv(R + 'repeat_maps_R3/repeat_stats_all.csv')
facts['S11'] = dict(run_obs=sm.share_run_obs.median(), run_N2=sm.share_run_N2.median(), run_N1=sm.share_run_N1.median(),
                    rep=rp.groupby('L')[['streets_repeat', 'streets_repeat_N2', 'streets_repeat_N1', 'share_single_category', 'share_le2_categories']].median().to_dict())
json.dump(facts, open(OUT + 'facts.json', 'w', encoding="utf-8"), indent=1, default=str)
print('tables written to', OUT)
