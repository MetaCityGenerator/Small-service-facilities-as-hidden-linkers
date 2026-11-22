"""The order analysis (s04) on two synthetic cities: one with runs of like sites, one with shuffled streets."""
import json
import os
import subprocess
import sys

import numpy as np

from synthetic import street_sequences, write_city

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_planted_order_is_found_and_absent_order_is_not(tmp_path):
    chains = tmp_path / "chains"
    rng = np.random.default_rng(11)
    write_city(str(chains / "main"), "runs_city", street_sequences(400, rng, ordered=True))
    write_city(str(chains / "main"), "mixed_city", street_sequences(400, rng, ordered=False))
    out = tmp_path / "sequence"
    subprocess.run([sys.executable, os.path.join(ROOT, "code", "s04_sequence.py"), "runs_city", "mixed_city",
                    "--chains", str(chains), "--out", str(out), "--reps", "10", "--reps-nc", "1", "--reps-n3", "1"],
                   check=True, cwd=ROOT)
    res = {c: json.load(open(out / "main" / "R3" / c / "summary.json", encoding="utf-8")) for c in ("runs_city", "mixed_city")}
    runs, mixed = res["runs_city"], res["mixed_city"]
    # like sites next door, beyond what the street contains (observed / N2)
    assert runs["l2_same_obs"] / runs["l2_same_N2"] > 1.5
    assert abs(mixed["l2_same_obs"] / mixed["l2_same_N2"] - 1) < 0.08
    # in both cities like sites share streets (N2 / N1), because every street has its own mix
    assert runs["l2_same_N2"] / runs["l2_same_N1"] > 1.5
    assert mixed["l2_same_N2"] / mixed["l2_same_N1"] > 1.5
    # order carries neighbour information only where it was planted
    share = lambda r: (r["l2_I"] - r["l2_I_N2"]) / (r["l2_I"] - r["l2_I_N1"])
    assert share(runs) > 0.3
    assert abs(share(mixed)) < 0.1
