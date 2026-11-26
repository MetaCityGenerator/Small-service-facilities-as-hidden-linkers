"""The exact test at clear seams (s26) on streets written by hand."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code"))
import s26_clear_seams as cs  # noqa: E402

F, S, P = 0, 1, 3                                            # letters: food and drink, shopping, personal services
NAMES = ["restaurant", "specialty_store", "personal_or_beauty_service", "wellness_service"]
LETTER = np.array([F, S, P, P])


def test_wedge_needs_two_runs_of_other_letters():
    # street 0: F F [beauty] S S wellness      the salon stands between a run of food and a run of shopping
    # street 1: F beauty [F] S                 the salon has food on both sides: no wedge; the second food site
    #                                          stands between the salon and a shop, runs of one site each
    cat = np.array([0, 0, 2, 1, 1, 3, 0, 2, 0, 1])
    cid = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    let = LETTER[cat]
    m1, L, R = cs.wedges(let, cid, 1)
    assert np.flatnonzero(m1).tolist() == [2, 8]
    assert (L[2], R[2]) == (F, S) and (L[8], R[8]) == (P, S)
    m2, _, _ = cs.wedges(let, cid, 2)
    assert np.flatnonzero(m2).tolist() == [2]                # runs of two sites on each side
    m3, _, _ = cs.wedges(let, cid, 3)
    assert not m3.any()


def test_expectation_is_the_share_among_the_other_sites_of_the_street():
    # the wedge of street 0 is held by beauty; the street has one beauty and one wellness site of a third letter,
    # so each is expected there with probability 1/2
    cat = np.array([0, 0, 2, 1, 1, 3])
    cid = np.zeros(6, np.int64)
    Tg, Tc = cs.exact_test(cid, LETTER[cat], cat, NAMES, ks=[1])
    c = Tc.set_index("label")
    assert c.loc["personal_or_beauty_service", ["n", "O", "E"]].tolist() == [1, 1.0, 0.5]
    assert c.loc["wellness_service", ["n", "O", "E"]].tolist() == [1, 0.0, 0.5]
    assert "restaurant" not in c.index                       # a site of the run's own letter cannot hold the wedge
    g = Tg.set_index("group")
    assert g.loc["personal services", ["n", "O", "E"]].tolist() == [1, 1.0, 0.5]
    assert g.O.sum() == pytest.approx(g.E.sum())             # one wedge, one expected holder


def test_no_excess_when_third_letter_sites_are_placed_at_random():
    rng = np.random.default_rng(1)
    cats, cids = [], []
    for street in range(4000):
        third = rng.permutation([2, 3, 3, 3])                # one beauty and three wellness sites, in random order
        seq = [0, 0, third[0], 1, 1, third[1], 0, 0, third[2], 1, 1, third[3]]
        cats += seq
        cids += [street] * len(seq)
    cat = np.array(cats)
    Tg, _ = cs.exact_test(np.array(cids), LETTER[cat], cat, NAMES, ks=[1, 2])
    for k in (1, 2):
        r = Tg[(Tg.k == k) & (Tg.group == "personal services")].iloc[0]
        assert r.n > 5000
        assert r.O / r.E == pytest.approx(1.0, abs=0.04)
