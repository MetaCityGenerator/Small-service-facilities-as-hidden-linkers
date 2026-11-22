"""The pipeline on the three sample cities (Kigali, Kochi, Cambridge UK): runs the core stages and the
checks with few shuffles and compares exact quantities with stored values. Takes about a minute."""
import json
import os
import subprocess
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CITIES = ["kigali", "kochi_japan", "cambridge_uk"]
OUT = os.path.join(ROOT, "data", "output", "revision")
EXPECTED = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "expected_sample.json"), encoding="utf-8"))


@pytest.fixture(scope="module")
def pipeline():
    have = all(os.path.exists(os.path.join(ROOT, "data", "input", "city_v2", c, f"{c}_place.geoparquet")) for c in CITIES)
    if not have:
        pytest.skip("sample cities not found in data/input/city_v2")
    subprocess.run([sys.executable, os.path.join(ROOT, "run_pipeline.py"), *CITIES, "--quick", "--stages", "core", "checks"],
                   check=True, cwd=ROOT)
    return OUT


def test_chains(pipeline):
    for c in CITIES:
        log = json.load(open(os.path.join(pipeline, "chains", "main", c, f"{c}_build_log.json"), encoding="utf-8"))
        for k, v in EXPECTED["chains"][c].items():
            assert log[k] == v, (c, k)


def test_order_along_streets(pipeline):
    S = pd.read_csv(os.path.join(pipeline, "sequence", "main", "R3", "_summary_all.csv")).set_index("city")
    for c in CITIES:
        for k, v in EXPECTED["sequence"][c].items():
            assert S.loc[c, k] == pytest.approx(v, rel=1e-6), (c, k)
        assert S.loc[c, "l2_same_obs"] > S.loc[c, "l2_same_N2"] > S.loc[c, "l2_same_N1"]   # the two layers


def test_outputs_of_every_core_step(pipeline):
    for rel in EXPECTED["files"]:
        assert os.path.exists(os.path.join(pipeline, *rel.split("/"))), rel


def test_neighbour_diversity_predicts_joining(pipeline):
    D = pd.read_csv(os.path.join(pipeline, "checks", "D_join_prob.csv"))
    d = D[D["size"] >= 30]
    assert d["mean"].corr(d["pred"]) > 0.5
    assert ((d["pred"] >= 0) & (d["pred"] <= 1)).all()
