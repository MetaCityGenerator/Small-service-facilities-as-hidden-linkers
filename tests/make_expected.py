"""Write tests/expected_sample.json from a finished run on the sample cities (run once by the authors)."""
import json, os, sys
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(ROOT, "data", "output", "revision")
C = ["kigali", "kochi_japan", "cambridge_uk"]
E = {"chains": {}, "sequence": {}, "files": []}
for c in C:
    log = json.load(open(os.path.join(OUT, "chains", "main", c, f"{c}_build_log.json"), encoding="utf-8"))
    E["chains"][c] = {k: log[k] for k in ("poi_total", "poi_after_stack_filter", "poi_assigned", "chains_nonempty", "chains_n_ge3")}
S = pd.read_csv(os.path.join(OUT, "sequence", "main", "R3", "_summary_all.csv")).set_index("city")
for c in C:
    E["sequence"][c] = {k: float(S.loc[c, k]) for k in ("pois", "sites", "streets", "l2_pairs", "l2_same_obs", "l2_same_N2", "l2_same_N1", "l1_same_N2")}
E["files"] = ["analysis/main/summary_all_cities.csv", "sequence/main/R3/_summary_all.csv", "junctions/main/R3/_summary_all.csv",
              "generative/main/R3/_reproduced.csv", "street_types/R3/_types.csv", "local_diversity/R3/_local_diversity.csv",
              "linkers/R3/_linkers_labels.csv", "phrases/R3/_runs.csv", "grammar/R3/_grammar_letters6.csv",
              "grammar/R3/_grammar_l2_pairs.csv", "dialects/_features.csv", "networks/R3/_cities.csv",
              "checks/A_interleave_noise.csv", "checks/D_join_prob.csv", "clear_seams/_groups.csv"]
json.dump(E, open(os.path.join(ROOT, "tests", "expected_sample.json"), "w", encoding="utf-8"), indent=1)
print(json.dumps(E)[:300])
